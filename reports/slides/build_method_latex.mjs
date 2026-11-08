import fs from 'node:fs/promises';
import vm from 'node:vm';
import path from 'node:path';

// Reuse the checked slide content without rasterizing it. All output text,
// equations and tables are native LaTeX and can be edited in the .tex file.
const root='C:/workspace/project/ABC2027';
const out=path.join(root,'output/pdf');
await fs.mkdir(out,{recursive:true});
const source=await fs.readFile(path.join(root,'reports/slides/build_method_basic.mjs'),'utf8');
function shape(config) {
 const item={...config,content:'',style:{}};
 const value={};
 Object.defineProperty(value,'style',{set(v){item.style=v;},get(){return item.style;}});
 Object.defineProperty(item,'text',{set(v){item.content=v;},get(){return value;}});
 return item;
}
const capture={slides:{items:[],add(){
 const s={background:{},elements:[],speakerNotes:{}};
 s.shapes={add(cfg){const q=shape(cfg);s.elements.push(q);return q;}};
 s.tables={add(cfg){
  const t={...cfg,type:'table',rows:cfg.values.map(()=>({})),data:cfg.values.map(row=>row.map(value=>({value,text:{},fill:'#FFFFFF'}))),borders:{assign(){}},cells:{block(){return {assign(){}};}}};
  t.getCell=(r,c)=>t.data[r][c]; s.elements.push(t);return t;
 }};
 this.items.push(s);return s;
}}};
const start=source.indexOf('const C =');
const end=source.indexOf('await fs.writeFile(path.join(OUT');
vm.runInNewContext(source.slice(start,end),{Presentation:{create:()=>capture}});

// Equations are authored semantically, not converted one Unicode glyph at a time.
// n indexes frames; physical time is t_n=n/f_s. Roman subscripts are labels.
function raw(n, starts, latex, change={}) {
 const q=capture.slides.items[n-1].elements.find(e=>e.geometry==='textbox'&&e.content.startsWith(starts));
 if(!q) throw new Error(`Missing math target: slide ${n}, ${starts}`);
 q.latex=latex;
 if(change.size) q.style.fontSize=change.size;
 if(change.top) q.position.top=change.top;
}
function formula(n,latex,x,y,w,size=27) {
 capture.slides.items[n-1].elements.push({geometry:'textbox',content:'',latex,
  position:{left:x,top:y,width:w,height:100},style:{fontSize:size,color:'#2B6388',bold:false}});
}
function compactTable(n,y,h) {
 const t=capture.slides.items[n-1].elements.find(e=>e.type==='table');
 t.top=y;t.height=h;t.rows.forEach(r=>r.height=h/t.rows.length);
 return t;
}
raw(4,'tIoU =',String.raw`\(\displaystyle \operatorname{tIoU}(I,\widehat I)=\frac{|I\cap\widehat I|}{|I\cup\widehat I|}\)
\par\vspace{0.8em} \(|I|\): thời lượng của khoảng \(I\).
\par\vspace{0.8em} Ví dụ: \(I=[10;12)\), \(\widehat I=[10{,}5;12{,}5)\).
\par\vspace{0.7em} \(\displaystyle \operatorname{tIoU}=\frac{1{,}5}{2{,}5}=0{,}60\).`,{size:25});
raw(4,'F1 =',String.raw`\(\displaystyle F_1(\theta)=\frac{2\,\mathrm{TP}_{\theta}}{2\,\mathrm{TP}_{\theta}+\mathrm{FP}_{\theta}+\mathrm{FN}_{\theta}}\)
\par\vspace{1em} \(\displaystyle \overline{F}_1=\frac{1}{3}\sum_{\theta\in\Theta}F_1(\theta),\qquad\Theta=\{0{,}1;0{,}3;0{,}5\}\)
\par\vspace{0.8em} \(\theta\) là ngưỡng tIoU để ghép event.\par Mỗi GT ghép tối đa một dự đoán.`,{size:24});
raw(6,'bₜ =',String.raw`\(\displaystyle b_n=(1-\alpha)b_{n-1}+\alpha x_n\)
\par\vspace{0.7em} \(r_n=x_n-b_n,\qquad b_0=x_0\)
\par\vspace{0.9em} Nền \(b_n\) thay đổi chậm, \(\tau=3\,\mathrm{s}\).
\par Residual biểu diễn sai khác với nền.`,{size:25});
raw(6,'dₜ =',String.raw`\(\displaystyle d_n=x_n-x_{n-1},\qquad d_0=0\)
\par\vspace{0.9em} Sai phân giữa hai frame cách nhau \(20\,\mathrm{ms}\).
\par\vspace{0.7em} \(x_n\): CIR tại frame \(n\), tính riêng\par cho từng radar và từng range bin.`,{size:25});
raw(6,'α =',String.raw`\(\displaystyle \alpha=1-\exp\!\left(-\frac{1}{f_s\tau}\right)\approx0{,}00664,\qquad f_s=50\,\mathrm{Hz}\)`,{top:589,size:27});
raw(7,'Đầu vào chuẩn hóa:',String.raw`\(\displaystyle z_{n,r,c,k}=\operatorname{arsinh}\!\left(\frac{u_{n,r,c,k}}{s_{r,c}}\right)\)`,{top:145,size:30});
formula(7,String.raw`\(\displaystyle s_{r,c}=\sqrt{\frac{1}{368\,|\mathcal T_{\mathrm{train}}|}\sum_{n\in\mathcal T_{\mathrm{train}}}\sum_{k=1}^{368}u_{n,r,c,k}^{\,2}}\)`,56,220,1168,25);
compactTable(7,320,190);
raw(7,'Fit trên train.',String.raw`\(u\): residual hoặc sai phân. \(r\): radar, \(c\): kênh, \(k\): bin.\par \(\mathcal T_{\mathrm{train}}\): toàn bộ frame train. Giữ cố định \(s_{r,c}\) khi suy luận.`,{top:535,size:23});
raw(8,'Tensor mỗi batch:',String.raw`\(\displaystyle \mathbf X\in\mathbb R^{B\times3\times2\times400\times368}\)\qquad (\(B\): batch size)`,{size:29});
raw(10,'Dilation:',String.raw`Dilation: \(1,2,4,8,16\).\par Giữ 96 kênh đặc trưng.
\par\vspace{0.7em} Head tạo logit \(\ell_n\) cho từng frame.
\par\vspace{0.7em} \(\displaystyle p_n=\sigma(\ell_n)=\frac{1}{1+\exp(-\ell_n)}\)`,{size:25});
raw(14,'F_kết_hợp',String.raw`\(\displaystyle \mathbf F_{\mathrm{fused}}=\mathbf F_{\mathrm{radar}}+g\,\mathbf F_{\mathrm{context}}\)`,{size:32});
raw(14,'g là',String.raw`\(g\in\mathbb R\) là hệ số học được, khởi tạo \(g=0{,}1\).\par Hai nhánh có cùng kích thước đặc trưng trước phép cộng.\par Đặc trưng kết hợp đi vào TCN chính và head dự đoán té.`,{size:25});
raw(15,'P_cũ =',String.raw`\(\displaystyle p_{\mathrm{old},n}=\frac{1}{4}\sum_{m=1}^{4}p_{n}^{(\mathrm{old},m)}\)\qquad Trung bình 4 mô hình cũ.`,{size:29});
raw(15,'P_context =',String.raw`\(\displaystyle p_{\mathrm{ctx},n}=\frac{1}{2}\sum_{m=1}^{2}p_{n}^{(\mathrm{ctx},m)}\)\qquad Trung bình 2 mô hình context.`,{size:29});
raw(15,'P_blend =',String.raw`\(\displaystyle p_{\mathrm{blend},n}=0{,}75\,p_{\mathrm{old},n}+0{,}25\,p_{\mathrm{ctx},n}\)`,{size:32});
raw(15,'Một đường xác suất',String.raw`\(p_n^{(\cdot,m)}\): xác suất của mô hình thứ \(m\) tại frame \(n\).\par Dùng \(p_{\mathrm{blend},n}\) tìm event chính.\par Giữ riêng \(p_{\mathrm{ctx},n}\) để đề xuất event bổ sung.`,{size:26});
raw(17,'1. Tìm đoạn',String.raw`1. Tìm đoạn liên thông \(J\) có \(p_n\geq\tau_{\mathrm{low}}\) với mọi \(n\in J\).\par
2. Giữ \(J\) nếu \(\max_{n\in J}p_n\geq\tau_{\mathrm{high}}\).\par
3. Gộp đoạn đủ gần, rồi bỏ đoạn ngắn hơn độ dài tối thiểu.\par\vspace{0.5em}
4. Score ban đầu: \(\displaystyle s(J)=\frac{1}{|J|}\sum_{n\in J}p_n\), với \(|J|\) là số frame.`,{size:25});
compactTable(18,156,300);
formula(18,String.raw`\(\displaystyle q_m(J)=\frac{1}{|J|}\sum_{n\in J}\mathbf 1\!\left[p_n^{(\mathrm{ctx},m)}\geq0{,}35\right]\geq0{,}20,\quad m\in\{1,2\}\)`,56,478,1168,25);
raw(18,'Tên cấu hình',String.raw`\(\mathbf 1[\cdot]\): bằng 1 nếu điều kiện đúng, bằng 0 nếu sai. \(J\): tập frame của ứng viên.`,{top:615,size:23});
// The consensus formula is a formal statement of the existing rule, not a new gate.
capture.slides.items[17].speakerNotes.text+='\nKý hiệu: J là tập frame của ứng viên, |J| là số frame; hàm chỉ báo bằng 1 khi điều kiện đúng, bằng 0 nếu sai.';

// Inline math in remaining text/table cells. Keep CSV field names literal.
function rich(value) {
 const tokens=new Map([
 ['P_blend',String.raw`\(p_{\mathrm{blend},n}\)`],
 ['P_context',String.raw`\(p_{\mathrm{ctx},n}\)`],
 ['[t_start, t_end)',String.raw`\([t_{\mathrm{start}},t_{\mathrm{end}})\)`],
 ['max(p)',String.raw`\(\max_n p_n\)`],
 ['p ≥ 0,35',String.raw`\(p_n\geq0{,}35\)`],
 ['10⁻⁴',String.raw`\(10^{-4}\)`],['10⁻⁵',String.raw`\(10^{-5}\)`],
 ['3 × 10⁻⁴',String.raw`\(3\times10^{-4}\)`],['3 × 10⁻⁵',String.raw`\(3\times10^{-5}\)`],
 ['F1@0,1',String.raw`\(F_1(0{,}1)\)`],['F1@0,3',String.raw`\(F_1(0{,}3)\)`],['F1@0,5',String.raw`\(F_1(0{,}5)\)`],
 ['F1',String.raw`\(F_1\)`],
 ]);
 const pattern=new RegExp([...tokens.keys()].sort((a,b)=>b.length-a.length).map(t=>t.replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('|'),'g');
 let result='',last=0;
 for(const m of String(value).matchAll(pattern)) {result+=esc(String(value).slice(last,m.index))+tokens.get(m[0]);last=m.index+m[0].length;}
 return result+esc(String(value).slice(last));
}

function esc(value) {
 const map={'\\':'\\textbackslash{}','&':'\\&','%':'\\%','$':'\\$','#':'\\#','_':'\\_','{':'\\{','}':'\\}','~':'\\textasciitilde{}','^':'\\textasciicircum{}',
 '−':'\\ensuremath{-}','–':'--','—':'---','×':'\\ensuremath{\\times}','≥':'\\ensuremath{\\geq}','≤':'\\ensuremath{\\leq}','±':'\\ensuremath{\\pm}',
 'α':'\\ensuremath{\\alpha}','τ':'\\ensuremath{\\tau}','≈':'\\ensuremath{\\approx}','ₜ':'\\ensuremath{_{t}}','₁':'\\ensuremath{_{1}}','₋':'\\ensuremath{_{-}}',
 '⁻':'\\ensuremath{^{-}}','⁴':'\\ensuremath{^{4}}','⁵':'\\ensuremath{^{5}}','·':'\\textperiodcentered{}'};
 return String(value).replace(/[ₜ₁₋]+|[⁻⁴⁵]+|[\\&%$#_{}~^−–—×≥≤±ατ≈·]/g,c=>{
  if(/^[ₜ₁₋]+$/.test(c)) return '\\ensuremath{_{'+c.replace(/ₜ/g,'t').replace(/₁/g,'1').replace(/₋/g,'-')+'}}';
  if(/^[⁻⁴⁵]+$/.test(c)) return '\\ensuremath{^{'+c.replace(/⁻/g,'-').replace(/⁴/g,'4').replace(/⁵/g,'5')+'}}';
  return map[c];
 }).replace(/\n+/g,n=>n.length>1?'\\par\\vspace{0.7em}\\noindent ':'\\\\\n');
}
const bp=x=>(x*.75).toFixed(3)+'bp';
const color=hex=>String(hex||'#374151').replace('#','');
function pos(x,y,w,body){return `\\begin{textblock*}{${bp(w)}}(${bp(x)},${bp(y)})\n${body}\n\\end{textblock*}\n`;}
function nativeTable(t){
 const widths=t.columnWidths;
 const border=.45*(widths.length+1)/widths.length;
 let output=`{\\setlength{\\tabcolsep}{9bp}\\setlength{\\arrayrulewidth}{0.45bp}\\arrayrulecolor{rulegray}\n\\begin{tabular}{|${widths.map(w=>`p{${(w*.75-18-border).toFixed(3)}bp}`).join('|')}|}\\hline\n`;
 for(let r=0;r<t.data.length;r++) {
  output+=t.data[r].map((c,i)=>{
   const st=c.text.style;
   const h=(t.rows[r].height*.75-.45).toFixed(3);
   const w=(widths[i]*.75-18-border).toFixed(3);
   return `\\cellcolor[HTML]{${color(c.fill)}}\\parbox[c][${h}bp][c]{${w}bp}{\\raggedright\\fontsize{${(st.fontSize*.75).toFixed(2)}}{${(st.fontSize*.9).toFixed(2)}}\\selectfont\\color[HTML]{${color(st.color)}}${st.bold?'\\bfseries ':''}${rich(c.value)}}`;
  }).join(' & ')+` \\\\ \\hline\n`;
 }
 output+='\\end{tabular}}';
 return pos(t.left,t.top,t.width,output);
}
let tex=String.raw`% ABC 2027 Track 1: editable Vietnamese Beamer source.
% Compile with XeLaTeX (twice) or Tectonic. No external image assets required.
% In Overleaf: choose XeLaTeX. Arial is used if installed, otherwise TeX Gyre Heros.
% Speaker narration and source paths are included in hidden Beamer notes.
\documentclass[aspectratio=169]{beamer}
\usepackage{fontspec}
\usepackage{fix-cm}
\usepackage{amsmath,amssymb,bm}
\usepackage{array,colortbl}
\usepackage[absolute,overlay]{textpos}
\geometry{paperwidth=960bp,paperheight=540bp}
\IfFontExistsTF{Arial}{\setsansfont{Arial}}{\setsansfont{TeX Gyre Heros}}
\renewcommand{\familydefault}{\sfdefault}
\usefonttheme{professionalfonts}
\setbeamertemplate{navigation symbols}{}
\setbeamertemplate{headline}{}
\setbeamertemplate{footline}{}
\setbeameroption{hide notes}
\definecolor{ink}{HTML}{374151}
\definecolor{rulegray}{HTML}{CDD3DA}
\setbeamercolor{normal text}{fg=ink,bg=white}
\textblockorigin{0bp}{0bp}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\hypersetup{pdftitle={ABC 2027: Phương pháp và kết quả},pdfsubject={Radar fall event detection},pdfauthor={ABC 2027 Track 1}}
\begin{document}
`;
for(let i=0;i<capture.slides.items.length;i++) {
 const s=capture.slides.items[i];
 tex+=`\n% ================= SLIDE ${i+1} =================\n\\begin{frame}[plain,t]\n`;
 for(const item of s.elements){
  if(item.type==='table') tex+=nativeTable(item);
  else if(item.geometry==='textbox') {
   const p=item.position,st=item.style;
   const body=`{\\raggedright\\fontsize{${(st.fontSize*.75).toFixed(2)}}{${(st.fontSize*.9).toFixed(2)}}\\selectfont\\color[HTML]{${color(st.color)}}${st.bold?'\\bfseries ':''}${item.latex??rich(item.content)}\\par}`;
   tex+=pos(p.left,p.top,p.width,body);
  } else if(item.geometry==='rect') {
   const p=item.position;
   tex+=pos(p.left,p.top,p.width,`{\\color[HTML]{${color(item.fill)}}\\rule{${bp(p.width)}}{${bp(p.height)}}}`);
  }
 }
 // Hidden notes do not alter the 24-slide PDF.
 tex+=`\\note{\\small ${esc(s.speakerNotes.text)}}\n\\end{frame}\n`;
}
tex+='\\end{document}\n';
await fs.writeFile(path.join(out,'ABC2027_phuong_phap_va_ket_qua_vi.tex'),tex,'utf8');
console.log(`Native LaTeX written, ${capture.slides.items.length} slides.`);
