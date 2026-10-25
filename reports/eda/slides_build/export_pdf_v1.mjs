import fs from 'node:fs/promises';
import {Presentation,registerPdfFontFace} from 'file:///C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const root='C:/workspace/project/ABC2027';
const state=JSON.parse(await fs.readFile(root+'/tmp/pdfs/eda_presentation_state.json','utf8'),(_k,v)=>v?.$bytes?new Uint8Array(Buffer.from(v.$bytes,'base64')):v?.$bigint?BigInt(v.$bigint):v);
for(const [file,weight,style] of [['times.ttf',400,'normal'],['timesbd.ttf',700,'normal'],['timesi.ttf',400,'italic'],['timesbi.ttf',700,'italic']]){
  registerPdfFontFace({family:'Times New Roman',weight,style,source:new Uint8Array(await fs.readFile('C:/Windows/Fonts/'+file))});
}
const presentation=await Presentation.load(state);
const pdf=await presentation.export({format:'pdf'});
await fs.mkdir(root+'/output/pdf',{recursive:true});
const target=root+'/output/pdf/ABC2027_EDA_Report.pdf';
await fs.writeFile(target,new Uint8Array(await pdf.arrayBuffer()));
console.log(JSON.stringify({target,slides:presentation.slides.items.length,bytes:pdf.size}));
