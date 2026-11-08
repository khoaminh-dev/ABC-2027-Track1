"""Fold-specific preprocessing, fixed-epoch neural training and resumable inference."""
import copy
import gc
import time
import io
from contextlib import redirect_stdout


def or_atomic_torch(obj, path):
    path = Path(path)
    tmp = path.with_name(path.name+'.pending')
    torch.save(obj,tmp)
    tmp.replace(path)


def or_save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.stem+'.pending.npz')
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    ign_json_save({'sha256':ign_file_sha(path)},path.with_suffix('.sha.json'))


def or_load_npz(path):
    path = Path(path)
    meta = json.loads(path.with_suffix('.sha.json').read_text())
    if ign_file_sha(path)!=meta['sha256']:
        raise IOError(f'Cache checksum mismatch: {path}')
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def or_close(ds):
    for m in list(ds.features.values())+list(ds.targets.values()):
        m._mmap.close()


def or_prepare_context(fit_ids, predict_ids, folder):
    """RMS and descriptor scaler see only fitting streams, never held-out frames."""
    if not fit_ids or any(not s.startswith('train_') for s in fit_ids) or set(fit_ids)&set(predict_ids):
        raise ValueError('Fold isolation failed')
    total = sum(cache_manifest['streams'][s]['frames'] for s in fit_ids)
    rms = np.sqrt(sum(np.asarray(cache_manifest['streams'][s]['sumsq']) for s in fit_ids)/(total*368))
    paths, hashes = {}, {}
    folder.mkdir(parents=True,exist_ok=True)
    for sid in sorted(set(fit_ids)|set(predict_ids)):
        reduced = OR_DIR/'reduced'/f'{sid}.npz'
        if reduced.exists():
            reduced_data = or_load_npz(reduced)
        else:
            row = cache_index.loc[cache_index.stream_id.eq(sid)].iloc[0]
            n = int(row.frames)
            bands, energy = np.empty((n,3,4)), np.empty((n,3,2,4))
            feature_map = np.load(row.feature_path,mmap_mode='r',allow_pickle=False)
            with h5py.File(ign_sources[sid],'r') as h:
                if not np.allclose(np.asarray(h['t']).reshape(-1),np.arange(n)/RATE_HZ,rtol=0,atol=1e-5):
                    raise ValueError('Timestamp alignment')
                for a in range(0,n,CHUNK_FRAMES):
                    b=min(n,a+CHUNK_FRAMES)
                    bands[a:b],energy[a:b]=ctx_reduce(h['cir'][:,a:b],feature_map[a:b],np.ones((3,2)))
            feature_map._mmap.close()
            or_save_npz(reduced,bands=bands,energy=energy)
            reduced_data=dict(bands=bands,energy=energy)
        destination = folder/f'{sid}.npy'
        local = CACHE_DIR/f'or_{OR_KEY}_{folder.name}_{sid}.npy'
        meta = destination.with_suffix('.sha.json')
        if destination.exists():
            digest = json.loads(meta.read_text())['sha256']
            if ign_file_sha(destination)!=digest:
                raise IOError(f'Corrupt descriptor: {destination}')
            if not local.exists() or ign_file_sha(local)!=digest:
                shutil.copyfile(destination,local)
        else:
            d, names = ctx_descriptors(reduced_data['bands']/rms[None,:,0,None],
                                      reduced_data['energy']/rms[None,:,:,None]**2)
            assert len(names)==129
            pending = local.with_suffix('.pending.npy')
            np.save(pending,d,allow_pickle=False)
            pending.replace(local)
            tmp = destination.with_suffix('.pending.npy')
            shutil.copyfile(local,tmp)
            digest = ign_file_sha(local)
            if ign_file_sha(tmp)!=digest:
                raise IOError('Descriptor copy mismatch')
            tmp.replace(destination)
            ign_json_save({'sha256':digest},meta)
            del d
        paths[sid],hashes[sid]=str(local),digest
        del reduced_data
    scaler = ctx_fit_scaler(np.load(paths[s],allow_pickle=False) for s in fit_ids)
    assert scaler['train_frames']==total
    ign_json_save(dict(fit_ids=fit_ids,predict_ids=predict_ids,rms=rms.tolist(),scaler=scaler,
                       descriptor_hashes=hashes),folder/'preprocessing.json')
    print(f'{folder.name}: RMS/scaler fit {len(fit_ids)} train streams; held {len(predict_ids)} | PASS',flush=True)
    return rms,scaler,paths


def or_train_pair(fit_ids, predict_ids, tag):
    """Two scratch models (old/context), no validation/checkpoint selection."""
    folder = OR_DIR/tag
    folder.mkdir(exist_ok=True)
    rms, scaler, paths = or_prepare_context(fit_ids,predict_ids,OR_DIR/('descriptors_'+tag))
    fit_index = cache_index.loc[cache_index.stream_id.isin(fit_ids)].copy()
    fit_index['split']='train'
    eval_index = cache_index.loc[cache_index.stream_id.isin(predict_ids)].copy()
    eval_index['split']='val'  # dataset grid mode; IDs stay unchanged
    fit_gt = [g for g in gt_records if g['stream_id'] in fit_ids]
    assert all(g['stream_id'].startswith('train_') for g in fit_gt)
    output={}
    for arm in ['old','context']:
        seed=2027
        cfg={**OR_MODEL_CONFIG,'use_context':arm=='context','context_features':129,'context_width':32}
        directory=folder/arm
        directory.mkdir(exist_ok=True)
        contract=dict(study=OR_KEY,fit_ids=fit_ids,predict_ids=predict_ids,model=cfg,seed=seed,
                      epochs=OR_CONFIG['epochs'],rms=rms.tolist(),scaler=scaler)
        last=directory/'last.pt'
        torch.manual_seed(seed)
        if DEVICE.type=='cuda': torch.cuda.manual_seed_all(seed)
        net=ContextFallNet(cfg).to(DEVICE)
        optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4)
        completed,history=0,[]
        if last.exists():
            saved=torch.load(last,map_location='cpu',weights_only=True)
            if saved['contract']!=contract:
                raise ValueError('Resume contract mismatch')
            net.load_state_dict(saved['model_state'])
            if saved['fingerprint']!=state_fingerprint(net):
                raise IOError('Weights fingerprint mismatch')
            optimizer.load_state_dict(saved['optimizer'])
            for state in optimizer.state.values():
                for k,v in state.items():
                    if isinstance(v,torch.Tensor): state[k]=v.to(DEVICE)
            completed,history=saved['epoch'],saved['history']
            torch.set_rng_state(saved['cpu_rng'])
            if DEVICE.type=='cuda': torch.cuda.set_rng_state_all(saved['cuda_rng'])
            del saved
        train_ds=ContextWindowDataset(fit_index,fit_gt,'train',rms,
                    samples_per_epoch=OR_CONFIG['windows'],seed=seed,context_paths=paths,context_scaler=scaler)
        loader=DataLoader(train_ds,batch_size=OR_CONFIG['batch'],shuffle=False,num_workers=0)
        total_epochs=OR_CONFIG['epochs']
        for epoch in range(completed+1,total_epochs+1):
            # Epoch-local RNG makes restart of an interrupted epoch reproducible.
            torch.manual_seed(seed+epoch)
            if DEVICE.type=='cuda': torch.cuda.manual_seed_all(seed+epoch)
            train_ds.set_epoch(epoch)
            net.train()
            lr=3e-4*epoch/2 if epoch<=2 else 3e-5+.5*(3e-4-3e-5)*(1+math.cos(math.pi*(epoch-2)/max(1,total_epochs-2)))
            for group in optimizer.param_groups: group['lr']=lr
            began=time.perf_counter()
            loss_sum,valid_count=0.,0
            sampled=hashlib.sha256()
            for batch in loader:
                if not set(batch['stream_id']).issubset(fit_ids):
                    raise AssertionError('Held-out sample in loss')
                optimizer.zero_grad(set_to_none=True)
                y=batch['y'].to(DEVICE)
                logits=net(batch['x'].to(DEVICE),batch['context'].to(DEVICE))
                loss=masked_core_bce(logits,y)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                optimizer.step()
                nv=int((y>=0).sum())
                loss_sum+=loss.item()*nv
                valid_count+=nv
                for sid,start in zip(batch['stream_id'],batch['core_start'].tolist()):
                    sampled.update(f'{sid}:{start};'.encode())
            history.append(dict(epoch=epoch,loss=loss_sum/max(1,valid_count),lr=lr,
                                seconds=time.perf_counter()-began,sampling_sha=sampled.hexdigest()))
            state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            or_atomic_torch(dict(contract=contract,epoch=epoch,model_state=state,optimizer=optimizer.state_dict(),
                       fingerprint=state_fingerprint(net),history=history,cpu_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if DEVICE.type=='cuda' else []),last)
            pd.DataFrame(history).to_csv(directory/'history.csv',index=False)
            print(f'{tag}/{arm} E{epoch:02d}/{total_epochs} | loss={history[-1]["loss"]:.4f} | {history[-1]["seconds"]:.0f}s',flush=True)
        or_close(train_ds)
        del train_ds,loader
        probability_path=directory/'held_probabilities.npz'
        prob_meta=directory/'probability_provenance.json'
        fingerprint=state_fingerprint(net)
        if probability_path.exists() and prob_meta.exists():
            if json.loads(prob_meta.read_text())['model_sha256']!=fingerprint:
                raise ValueError('Probability/weights mismatch')
            probabilities=or_load_npz(probability_path)
        else:
            ds=ContextWindowDataset(eval_index,[],'val',rms,context_paths=paths,context_scaler=scaler)
            loader=DataLoader(ds,batch_size=OR_CONFIG['batch'],shuffle=False,num_workers=0)
            with redirect_stdout(io.StringIO()):
                probabilities,_=predict_full_streams(net,loader,eval_index,DEVICE)
            or_close(ds)
            del ds,loader
            or_save_npz(probability_path,**probabilities)
            ign_json_save(dict(model_sha256=fingerprint,fit_ids=fit_ids,predict_ids=predict_ids,
                               selection='fixed last epoch, no held/val checkpoint selection'),prob_meta)
        assert set(probabilities)==set(predict_ids)
        for sid,p in probabilities.items():
            assert p.shape==(int(eval_index.loc[eval_index.stream_id.eq(sid),'frames'].iloc[0]),)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        output[arm]=probabilities
        del optimizer,net
        gc.collect()
        if DEVICE.type=='cuda': torch.cuda.empty_cache()
        print(f'{tag}/{arm}: final E{total_epochs} verified, probabilities saved',flush=True)
    histories=[pd.read_csv(folder/arm/'history.csv') for arm in ['old','context']]
    assert histories[0]['sampling_sha'].tolist()==histories[1]['sampling_sha'].tolist()
    return output,{sid:ctx_standardize(np.load(paths[sid],allow_pickle=False),scaler) for sid in predict_ids}
