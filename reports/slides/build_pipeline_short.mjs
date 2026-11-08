import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from 'file:///C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

const ROOT = 'C:/workspace/project/ABC2027';
const BUILD = path.join(ROOT, 'tmp/slides_pipeline_short');
await fs.mkdir(BUILD, { recursive: true });

const P = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const C = {
  ink: '#233240', muted: '#667481', blue: '#1F648D', blue2: '#2F86B7',
  pale: '#EAF3F8', cyan: '#DDF2F4', orange: '#F39A43', orangePale: '#FFF1E3',
  green: '#2E8B72', greenPale: '#E4F3EE', line: '#C9D4DC', white: '#FFFFFF', red: '#C44C4C'
};

function box(s, x, y, w, h, fill=C.white, line=C.line, radius='rounded-lg') {
  return s.shapes.add({ geometry: radius === 'none' ? 'rect' : 'roundRect', position: {left:x,top:y,width:w,height:h},
    fill, line:{style:'solid',fill:line,width:1.2}, borderRadius: radius });
}
function txt(s, value, x, y, w, h, size=24, bold=false, color=C.ink, align='left') {
  const t=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
  t.text=value;
  t.text.style={typeface:'Arial',fontSize:size,bold,color,alignment:align,verticalAlignment:'middle',insets:0,autoFit:'shrink'};
  return t;
}
function title(s, n, heading, sub='') {
  txt(s, String(n).padStart(2,'0'), 56, 30, 52, 42, 18, true, C.blue);
  txt(s, heading, 116, 25, 1108, 50, 34, true);
  s.shapes.add({geometry:'rect',position:{left:56,top:91,width:1168,height:2},fill:C.blue,line:{fill:'none',width:0}});
  if (sub) txt(s, sub, 56, 105, 1168, 38, 18, false, C.muted);
  txt(s, 'ABC 2027 Track 1', 56, 680, 300, 18, 12, false, C.muted);
  txt(s, `${n}/10`, 1155, 680, 69, 18, 12, true, C.muted, 'right');
}
function newSlide(n, heading, sub='') {
  const s=P.slides.add(); s.background.fill=C.white; title(s,n,heading,sub); return s;
}
function label(s, value, x, y, w, fill=C.pale, color=C.blue) {
  box(s,x,y,w,34,fill,fill,'rounded-full'); txt(s,value,x+8,y,w-16,34,15,true,color,'center');
}
function arrow(s, x, y, w=42, color=C.blue2) {
  s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:w,height:24},fill:color,line:{fill:color,width:0}});
}
function metric(s, value, name, x, y, w, accent=C.blue) {
  box(s,x,y,w,112,C.white,C.line,'rounded-xl');
  txt(s,value,x+12,y+12,w-24,48,32,true,accent,'center');
  txt(s,name,x+12,y+66,w-24,28,16,false,C.muted,'center');
}
function notes(s, body) { s.speakerNotes.text = body; }

// 1 — problem
{
  const s=newSlide(1,'Phát hiện té ngã trên stream radar liên tục','Từ tín hiệu thô đến các khoảng thời gian [t_start, t_end)');
  label(s,'ĐẦU VÀO',74,166,138);
  box(s,74,215,265,218,C.pale,C.blue,'rounded-xl');
  txt(s,'3 radar UWB',98,241,217,40,27,true,C.blue,'center');
  txt(s,'50 Hz · 368 bin',98,291,217,32,20,false,C.ink,'center');
  txt(s,'stream dài, nhiều hoạt động',98,340,217,58,19,false,C.muted,'center');
  arrow(s,365,309,62);
  label(s,'MÔ HÌNH',450,166,138,C.orangePale,C.orange);
  box(s,450,215,380,218,C.orangePale,C.orange,'rounded-xl');
  txt(s,'CNN–TCN + context',480,247,320,42,28,true,C.orange,'center');
  txt(s,'ensemble 6 mô hình',480,306,320,32,21,false,C.ink,'center');
  txt(s,'decoder theo thời gian',480,356,320,32,21,false,C.ink,'center');
  arrow(s,855,309,62);
  label(s,'ĐẦU RA',940,166,138,C.greenPale,C.green);
  box(s,940,215,265,218,C.greenPale,C.green,'rounded-xl');
  txt(s,'Event té ngã',964,247,217,40,27,true,C.green,'center');
  txt(s,'[t_start, t_end)',964,304,217,36,22,false,C.ink,'center');
  txt(s,'score xếp hạng',964,354,217,32,20,false,C.muted,'center');
  box(s,74,493,1131,82,C.white,C.line,'rounded-xl');
  txt(s,'HIỂU NHANH',98,508,155,24,15,true,C.blue);
  txt(s,'Không phải phân loại một clip đã cắt sẵn: mô hình phải tự tìm cú té trong toàn bộ stream.',253,502,922,46,22,true,C.ink);
  notes(s,'Bài toán không phải phân loại một clip đã cắt sẵn. Hệ thống nhận toàn bộ stream và phải tự tìm vị trí bắt đầu, kết thúc của mỗi cú té.');
}

// 2 — data
{
  const s=newSlide(2,'Dữ liệu và cách tạo cửa sổ','Giữ nguyên split chính thức; không dùng validation để cập nhật trọng số');
  metric(s,'13','stream train',56,165,180);
  metric(s,'6,18 h','thời lượng train',252,165,180);
  metric(s,'186','té evaluable',448,165,180);
  metric(s,'173','event ignored',644,165,180,C.orange);
  metric(s,'67','té validation',840,165,180,C.green);
  metric(s,'2,05 h','validation',1036,165,188,C.green);
  box(s,56,330,1168,254,C.white,C.line,'rounded-xl');
  txt(s,'CỬA SỔ 8 GIÂY = 400 FRAME',82,351,1116,33,19,true,C.blue,'center');
  box(s,96,418,260,78,C.pale,C.blue,'rounded-lg');
  txt(s,'2 s ngữ cảnh trước',108,432,236,50,21,true,C.blue,'center');
  box(s,356,402,512,110,C.orangePale,C.orange,'rounded-lg');
  txt(s,'4 s trung tâm · 200 frame',372,419,480,36,23,true,C.orange,'center');
  txt(s,'chỉ vùng này tính loss và giữ dự đoán',372,461,480,30,17,false,C.ink,'center');
  box(s,868,418,260,78,C.pale,C.blue,'rounded-lg');
  txt(s,'2 s ngữ cảnh sau',880,432,236,50,21,true,C.blue,'center');
  txt(s,'Tensor: B × 3 radar × 2 kênh × 400 × 368',56,593,1168,30,19,true,C.ink,'center');
  txt(s,'Hiểu nhanh: giống đọc một từ cùng phần câu đứng trước và sau để tránh hiểu sai ngữ cảnh.',56,629,1168,30,18,true,C.blue,'center');
  notes(s,'Train có 13 stream và 186 sự kiện evaluable. Mỗi cửa sổ dài tám giây, nhưng chỉ bốn giây giữa chịu trách nhiệm dự đoán; hai phía cung cấp ngữ cảnh.');
}

// 3 — preprocessing
{
  const s=newSlide(3,'Tiền xử lý tín hiệu','Hai cách nhìn chuyển động, chuẩn hóa chỉ bằng thống kê train');
  box(s,56,164,345,320,C.pale,C.blue,'rounded-xl');
  label(s,'KÊNH 1',82,188,105,C.white,C.blue);
  txt(s,'EMA residual',82,237,293,42,28,true,C.blue);
  txt(s,'bₙ = (1−α)bₙ₋₁ + αxₙ\nrₙ = xₙ − bₙ',82,297,293,92,24,false,C.ink);
  txt(s,'bₙ: nền cập nhật chậm\nrₙ: phần chuyển động còn lại',82,405,293,55,17,false,C.muted);
  box(s,467,164,345,320,C.orangePale,C.orange,'rounded-xl');
  label(s,'KÊNH 2',493,188,105,C.white,C.orange);
  txt(s,'Frame difference',493,237,293,42,28,true,C.orange);
  txt(s,'dₙ = xₙ − xₙ₋₁\nd₀ = 0',493,297,293,92,24,false,C.ink);
  txt(s,'dₙ lớn khi tín hiệu đổi nhanh\ntrong khoảng 20 ms',493,405,293,55,17,false,C.muted);
  box(s,878,164,346,320,C.greenPale,C.green,'rounded-xl');
  label(s,'CHUẨN HÓA',904,188,142,C.white,C.green);
  txt(s,'Train-only RMS',904,237,294,42,28,true,C.green);
  txt(s,'z = asinh(u / sᵣ,꜀)',904,303,294,55,25,false,C.ink);
  txt(s,'u là r hoặc d · sᵣ,꜀ là RMS train\nasinh giữ dấu và nén ngoại lệ',904,405,294,55,17,false,C.muted);
  box(s,56,505,1168,83,C.white,C.line,'rounded-xl');
  txt(s,'Ký hiệu',78,520,120,24,16,true,C.blue);
  txt(s,'xₙ: tín hiệu gốc · bₙ: nền EMA · rₙ: residual · dₙ: sai phân · n: chỉ số frame · r,c: radar và kênh',198,514,1000,33,16,false,C.ink);
  txt(s,'α ≈ 0,00664: mỗi frame nền chỉ dịch 0,664% về xₙ; τ = 3 s quyết định tốc độ thích nghi của nền.',198,549,1000,24,15,false,C.muted);
  txt(s,'α = 1 − exp[−1/(fₛτ)] · fₛ = 50 Hz · τ = 3 s',56,598,1168,26,18,true,C.blue,'center');
  txt(s,'Hiểu nhanh: kênh 1 so với “nền quen thuộc”; kênh 2 so với frame ngay trước đó.',56,628,1168,24,16,true,C.ink,'center');
  notes(s,'Tín hiệu được chuyển thành residual so với nền EMA và sai phân frame liên tiếp. Sau đó chia cho RMS fit riêng trên train và qua asinh để ổn định thang biên độ.');
}

// 4 — backbone
{
  const s=newSlide(4,'Backbone CNN–TCN','CNN học mẫu theo range; TCN học diễn biến theo thời gian');
  const xs=[56,260,464,668,872,1076];
  const ws=[150,150,150,150,150,148];
  const fills=[C.pale,C.pale,C.pale,C.orangePale,C.orangePale,C.greenPale];
  const lines=[C.blue,C.blue,C.blue,C.orange,C.orange,C.green];
  const heads=['CNN/radar','Ghép 3 radar','Project','TCN ×5','Head','p(t)'];
  const subs=['2→12→24→32','384 đặc trưng','384→96','d=1,2,4,8,16','96→1','sigmoid'];
  for(let i=0;i<6;i++){
    box(s,xs[i],236,ws[i],142,fills[i],lines[i],'rounded-xl');
    txt(s,heads[i],xs[i]+10,254,ws[i]-20,38,20,true,lines[i],'center');
    txt(s,subs[i],xs[i]+10,309,ws[i]-20,42,16,false,C.ink,'center');
    if(i<5) arrow(s,xs[i]+ws[i]+8,295,38,C.muted);
  }
  box(s,56,433,1168,110,C.white,C.line,'rounded-xl');
  txt(s,'Residual TCN block',84,452,225,32,20,true,C.orange);
  txt(s,'LayerNorm → Conv1D(k=3,d) → GELU → Dropout → Conv1D → cộng residual',309,446,875,48,19,false,C.ink);
  txt(s,'327.213 tham số · dropout 0,15',309,499,875,24,17,false,C.muted);
  txt(s,'Hiểu nhanh: CNN nhận ra “hình dạng”; TCN đọc “câu chuyện chuyển động” theo thời gian.',56,582,1168,44,23,true,C.blue,'center');
  notes(s,'CNN dùng chung cho ba radar và trích đặc trưng theo range. Sau khi ghép, TCN với dilation tăng dần học diễn biến ngắn và dài; head xuất xác suất từng frame.');
}

// 5 — context
{
  const s=newSlide(5,'Nhánh ngữ cảnh','Bổ sung 129 mô tả không dùng nhãn cho mỗi frame');
  box(s,56,166,465,380,C.pale,C.blue,'rounded-xl');
  txt(s,'129 đặc trưng/frame',82,190,413,38,27,true,C.blue,'center');
  const rows=[['24','năng lượng theo dải range'],['6','entropy theo range'],['3','tỷ phần chuyển động theo radar'],['96','so sánh trước/sau 1–2–4 s']];
  let yy=253;
  for(const [n,t] of rows){
    label(s,n,88,yy,58,C.white,C.blue); txt(s,t,164,yy,325,34,18,false,C.ink); yy+=62;
  }
  arrow(s,550,341,65,C.muted);
  box(s,644,166,580,380,C.orangePale,C.orange,'rounded-xl');
  txt(s,'Mã hóa và fusion',670,190,528,38,27,true,C.orange,'center');
  txt(s,'129 → 32',686,260,135,44,22,true,C.ink,'center');
  arrow(s,830,270,42,C.muted);
  txt(s,'TCN nhỏ\nd=1,2',884,250,125,70,20,true,C.ink,'center');
  arrow(s,1018,270,42,C.muted);
  txt(s,'32 → 96',1070,260,112,44,22,true,C.ink,'center');
  txt(s,'F_fused = F_radar + gF_context',686,365,496,52,27,true,C.orange,'center');
  txt(s,'g học được, khởi tạo 0,1',686,432,496,32,18,false,C.muted,'center');
  txt(s,'Hiểu nhanh: context phân biệt “một đỉnh mạnh” với “một diễn biến trước–trong–sau giống cú té”.',56,590,1168,40,22,true,C.blue,'center');
  notes(s,'Nhánh context dùng các thống kê năng lượng, entropy, đóng góp radar và thay đổi trước sau ở nhiều thang thời gian. Nó được mã hóa rồi cộng vào đặc trưng radar bằng một hệ số học được.');
}

// 6 — ensemble + decoder
{
  const s=newSlide(6,'Ensemble và giải mã event','Sáu mô hình bù sai số cho nhau; hai decoder tạo anchor và rescue');
  box(s,56,162,370,398,C.pale,C.blue,'rounded-xl');
  txt(s,'4 CNN–TCN',82,188,318,38,25,true,C.blue,'center');
  txt(s,'p_old = ¼ Σ p_old,m',82,246,318,38,21,false,C.ink,'center');
  txt(s,'trọng số nhóm: 75%',82,297,318,28,18,false,C.muted,'center');
  txt(s,'2 CNN–TCN + context',82,374,318,38,25,true,C.orange,'center');
  txt(s,'p_ctx = ½ Σ p_ctx,m',82,432,318,38,21,false,C.ink,'center');
  txt(s,'trọng số nhóm: 25%',82,483,318,28,18,false,C.muted,'center');
  arrow(s,448,348,55,C.muted);
  box(s,530,162,310,398,C.orangePale,C.orange,'rounded-xl');
  txt(s,'Blend',556,188,258,38,25,true,C.orange,'center');
  txt(s,'p = 0,75p_old\n+ 0,25p_ctx',556,246,258,80,23,true,C.ink,'center');
  txt(s,'E35',556,371,258,34,23,true,C.orange,'center');
  txt(s,'high 0,80 · low 0,30\ngap 0,40 s · min 0,20 s',556,416,258,70,17,false,C.ink,'center');
  arrow(s,862,348,55,C.muted);
  box(s,944,162,280,398,C.greenPale,C.green,'rounded-xl');
  txt(s,'Event cuối',970,188,228,38,25,true,C.green,'center');
  txt(s,'Anchor từ E35',970,253,228,30,19,true,C.ink,'center');
  txt(s,'+',970,294,228,30,25,true,C.green,'center');
  txt(s,'Rescue từ D08 context',970,337,228,45,19,true,C.ink,'center');
  txt(s,'đồng thuận 2 model\n≥20% frame có p≥0,35',970,410,228,70,17,false,C.ink,'center');
  txt(s,'Hiểu nhanh: giống hỏi nhiều chuyên gia; anchor là kết luận chính, rescue là ca được hai model context cùng xác nhận.',56,578,1168,44,19,true,C.blue,'center');
  txt(s,'Score dùng để xếp hạng matching; không phải xác suất đã hiệu chuẩn.',56,629,1168,24,15,false,C.muted,'center');
  notes(s,'Bốn mô hình cũ được lấy trung bình, hai mô hình context cũng được lấy trung bình, sau đó blend 75/25. Decoder E35 tạo anchor; decoder D08 của context có thể bổ sung rescue khi cả hai model context đồng thuận.');
}

// 7 — metric
{
  const s=newSlide(7,'Điểm số được tính như thế nào?','Phát hiện đúng chưa đủ; khoảng dự đoán phải chồng đủ tốt với khoảng thật');
  box(s,56,160,526,360,C.pale,C.blue,'rounded-xl');
  txt(s,'Temporal IoU',82,184,474,38,27,true,C.blue,'center');
  txt(s,'tIoU = |GT ∩ Pred| / |GT ∪ Pred|',82,244,474,50,23,true,C.ink,'center');
  box(s,102,327,340,34,C.orangePale,C.orange,'rounded-lg');
  txt(s,'GT: 10,0 → 12,0 s',110,327,324,34,17,true,C.orange,'center');
  box(s,196,377,340,34,C.greenPale,C.green,'rounded-lg');
  txt(s,'Pred: 10,5 → 12,5 s',204,377,324,34,17,true,C.green,'center');
  txt(s,'Giao = 1,5 s · Hợp = 2,5 s · tIoU = 0,60',82,448,474,34,18,true,C.ink,'center');
  box(s,630,160,594,360,C.orangePale,C.orange,'rounded-xl');
  txt(s,'Mean event F1',656,184,542,38,27,true,C.orange,'center');
  txt(s,'F₁(θ) = 2TPθ / (2TPθ + FPθ + FNθ)',656,245,542,46,22,true,C.ink,'center');
  txt(s,'Mean F₁ = [F₁(0,1) + F₁(0,3) + F₁(0,5)] / 3',656,315,542,52,20,true,C.ink,'center');
  txt(s,'Ngưỡng càng cao → yêu cầu biên thời gian càng chính xác.',656,400,542,36,18,false,C.muted,'center');
  txt(s,'Hiểu nhanh: 0,83204 là event F1 trung bình, không phải accuracy 83,204%.',56,572,1168,48,23,true,C.blue,'center');
  notes(s,'tIoU đo độ chồng giữa khoảng thật và khoảng dự đoán. Điểm cuối là trung bình F1 tại ba ngưỡng 0,1; 0,3; 0,5. Vì vậy 0,83204 không phải accuracy theo frame hay theo hành động.');
}

// 8 — result
{
  const s=newSlide(8,'Kết quả tốt nhất hiện tại','Validation development sau chọn checkpoint và cấu hình');
  box(s,56,154,1168,126,C.blue,C.blue,'rounded-xl');
  txt(s,'0,83204',80,167,330,65,46,true,C.white,'center');
  txt(s,'Mean event F1',80,228,330,30,18,false,C.white,'center');
  txt(s,'F1@0,1',472,174,160,30,16,false,'#DCECF5','center');
  txt(s,'0,89922',472,207,160,38,26,true,C.white,'center');
  txt(s,'F1@0,3',689,174,160,30,16,false,'#DCECF5','center');
  txt(s,'0,85271',689,207,160,38,26,true,C.white,'center');
  txt(s,'F1@0,5',906,174,160,30,16,false,'#DCECF5','center');
  txt(s,'0,74419',906,207,160,38,26,true,C.white,'center');
  metric(s,'55 / 7 / 12','TP / FP / FN @ tIoU 0,3',56,327,270,C.green);
  metric(s,'88,71%','precision @ 0,3',344,327,270,C.green);
  metric(s,'82,09%','recall @ 0,3',632,327,270,C.green);
  metric(s,'3,42/h','false alarms',920,327,304,C.orange);
  box(s,56,502,1168,95,C.orangePale,C.orange,'rounded-xl');
  txt(s,'Lưu ý khoa học',78,520,210,28,18,true,C.orange);
  txt(s,'Đây là kết quả development trên validation đã dùng để chọn mô hình — chưa phải điểm test độc lập.',288,514,908,47,21,true,C.ink);
  notes(s,'Cấu hình cuối đạt mean event F1 0,83204. Ở ngưỡng tIoU 0,3 có 55 TP, 7 FP và 12 FN. Cần trình bày đúng đây là validation development, chưa phải test độc lập.');
}

// 9 — explanation and limitations
{
  const s=newSlide(9,'Vì sao pipeline có hiệu quả?','Mỗi thành phần giải quyết một kiểu sai số khác nhau');
  const rows=[
    ['EMA + sai phân','Tách thay đổi chậm và nhanh','Nền vẫn có thể nhiễu'],
    ['CNN–TCN','Học mẫu range và diễn biến thời gian','Có thể overfit do dữ liệu ít'],
    ['Context','Bổ sung so sánh trước–sau','Dùng ngữ cảnh hai phía: offline'],
    ['Ensemble','Giảm sai số riêng từng seed/model','Tốn inference hơn'],
    ['Anchor + rescue','Tăng recall nhưng kiểm soát FP','Ngưỡng đã chọn trên validation']
  ];
  txt(s,'THÀNH PHẦN',74,165,255,30,16,true,C.blue);
  txt(s,'GIÚP GIẢI QUYẾT',349,165,385,30,16,true,C.blue);
  txt(s,'GIỚI HẠN CÒN LẠI',754,165,430,30,16,true,C.orange);
  let yy=205;
  for(let i=0;i<rows.length;i++){
    const fill=i%2===0?C.pale:C.white;
    box(s,56,yy,1168,72,fill,C.line,'rounded-lg');
    txt(s,rows[i][0],74,yy+10,255,52,18,true,i===4?C.green:C.ink);
    txt(s,rows[i][1],349,yy+10,385,52,18,false,C.ink);
    txt(s,rows[i][2],754,yy+10,430,52,18,false,i===4?C.orange:C.muted);
    yy+=78;
  }
  txt(s,'Kết luận khoa học: kết quả mạnh trên development, nhưng cần test/hold-out độc lập để xác nhận tổng quát hóa.',56,610,1168,36,19,true,C.blue,'center');
  notes(s,'Mỗi khối xử lý một vấn đề riêng: tiền xử lý nhấn mạnh chuyển động, CNN–TCN học biểu diễn, context bổ sung diễn biến, ensemble giảm phương sai và rescue tăng recall. Hạn chế quan trọng nhất là cấu hình được chọn trên validation và pipeline context hiện mang tính offline.');
}

// 10 — summary
{
  const s=newSlide(10,'Thông điệp chốt','Pipeline mạnh nhờ kết hợp biểu diễn học được, ngữ cảnh và quyết định theo event');
  const cards=[
    ['1','TÍN HIỆU','EMA residual + sai phân\n+ RMS train-only'],
    ['2','BIỂU DIỄN','CNN theo range\n+ TCN đa tỉ lệ thời gian'],
    ['3','NGỮ CẢNH','129 đặc trưng\ntrước/sau 1–2–4 s'],
    ['4','QUYẾT ĐỊNH','Ensemble 6 model\n+ anchor/rescue decoder']
  ];
  let x=56;
  for(let i=0;i<cards.length;i++){
    const [n,h,b]=cards[i]; const fill=i%2?C.orangePale:C.pale; const accent=i%2?C.orange:C.blue;
    box(s,x,180,266,255,fill,accent,'rounded-xl');
    label(s,n,x+20,202,50,C.white,accent);
    txt(s,h,x+20,267,226,36,20,true,accent,'center');
    txt(s,b,x+20,326,226,70,19,false,C.ink,'center');
    if(i<3) arrow(s,x+271,295,30,C.muted);
    x+=300;
  }
  box(s,56,493,1168,102,C.greenPale,C.green,'rounded-xl');
  txt(s,'Kết quả hiện tại',80,512,260,30,19,true,C.green);
  txt(s,'Mean event F1 = 0,83204',340,506,400,43,28,true,C.green,'center');
  txt(s,'Bước xác nhận tiếp theo: đánh giá trên test/hold-out độc lập.',760,506,430,45,20,true,C.ink,'center');
  notes(s,'Tóm lại, hệ thống dùng hai kênh tiền xử lý, CNN–TCN, nhánh context và ensemble sáu mô hình với decoder theo event. Kết quả hiện tại tốt nhưng vẫn cần test độc lập để xác nhận khả năng tổng quát.');
}

async function saveBlob(file, blob){ await fs.writeFile(file,new Uint8Array(await blob.arrayBuffer())); }
for (const [i,s] of P.slides.items.entries()) {
  await saveBlob(path.join(BUILD,`slide-${String(i+1).padStart(2,'0')}.png`), await P.export({slide:s,format:'png',scale:1}));
}
await saveBlob(path.join(BUILD,'montage.webp'), await P.export({format:'webp',montage:true}));
await (await PresentationFile.exportPptx(P)).save(path.join(BUILD,'candidate.pptx'));
console.log(`Built ${P.slides.items.length} slides in ${BUILD}`);

