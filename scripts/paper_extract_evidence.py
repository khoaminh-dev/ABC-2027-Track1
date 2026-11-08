"""Read executed notebook outputs, never execute their cells; preserve provenance."""
import hashlib
import json
from pathlib import Path
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper/abc2027_ieee/evidence'


class TableReader(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows=[]; self.row=None; self.cell=None
    def handle_starttag(self, tag, attrs):
        if tag=='tr': self.row=[]
        if tag in ('td','th'): self.cell=''
    def handle_data(self, data):
        if self.cell is not None: self.cell+=data
    def handle_endtag(self, tag):
        if tag in ('td','th') and self.cell is not None:
            self.row.append(self.cell.strip()); self.cell=None
        if tag=='tr' and self.row is not None:
            self.rows.append(self.row); self.row=None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [ROOT/'notebooks/experiments'/n for n in [
        '01_cnn_tcn_sweep.ipynb','02_ignored_supervision.ipynb','03_context_state_fusion.ipynb',
        '04_event_level_fusion.ipynb','05_stream_oof_proposal_refiner.ipynb',
        '06_recall_safe_six_model_refiner.ipynb','07_marginal_rescue_selector.ipynb','08_six_member_oof_marginal_selector.ipynb']]
    paths += [ROOT/'notebooks/submission/01_best083204_test_submission.ipynb',
              ROOT/'notebooks/baselines/01_historical_072_train.ipynb']
    manifest=[]
    for path in paths:
        nb=json.loads(path.read_text(encoding='utf-8')); tables=[]; logs=[]
        for ci, cell in enumerate(nb['cells']):
            for oi, output in enumerate(cell.get('outputs',[])):
                if 'text' in output: logs.append(''.join(output['text']))
                data=output.get('data',{})
                if 'text/html' in data:
                    parser=TableReader(); parser.feed(''.join(data['text/html']))
                    if parser.rows: tables.append({'cell_index':ci,'output_index':oi,'rows':parser.rows})
                elif 'text/plain' in data: logs.append(''.join(data['text/plain']))
        target=OUT/(path.stem+'.json')
        target.write_text(json.dumps({'source':str(path.relative_to(ROOT)),
            'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tables':tables,'logs':logs},ensure_ascii=False,indent=2),encoding='utf-8')
        manifest.append({'source':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'extracted':target.name,'table_count':len(tables)})
        print(path.stem, 'tables:',len(tables))
        if '04_event' in path.stem or '03_context' in path.stem:
            for i,t in enumerate(tables): print('TABLE',i, t['rows'][0], 'rows',len(t['rows'])-1)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__': main()
