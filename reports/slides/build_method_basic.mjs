import fs from 'node:fs/promises';
import path from 'node:path';
import { Presentation, PresentationFile } from 'file:///C:/Users/admin/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';

// Editable, text-and-table presentation following the user's basic academic reference.
const ROOT = 'C:/workspace/project/ABC2027';
const BUILD = path.join(ROOT, 'tmp/slides_method_basic');
const OUT = path.join(ROOT, 'reports/slides/output');
await fs.mkdir(BUILD, { recursive: true });
await fs.mkdir(OUT, { recursive: true });
const C = { ink:'#374151', blue:'#2B6388', muted:'#66717D', line:'#CDD3DA', pale:'#EEF3F7' };
const P = Presentation.create({slideSize:{width:1280,height:720}});
const notes = [];
const tableOwners = [];
const SRC = {
  data:'notebooks/baselines/04_latest_083204_train.ipynb',
  prep:'notebooks/cells/training02_prepare_cache.py',
  model:'notebooks/cells/training03_model_smoke.py',
  train:'notebooks/cells/training06_baseline_fit.py',
  eval:'data/src/abc2027/evaluate.py',
  decode:'notebooks/cells/training04_evaluation_pipeline.py',
  context:'notebooks/cells/context_state_features.py',
  contextModel:'notebooks/cells/context_state_model.py',
  members:'notebooks/cells/ensemble_retrain_run.py',
  contextTrain:'notebooks/cells/latest083_context_train.py',
  fusion:'notebooks/cells/event_fusion_core.py',
  export:'notebooks/cells/latest083_fusion_export.py',
  report:'reports/slides/progress_pipeline_source_2026-10-27.md',
};
function text(s, value, x, y, w, h, size=26, bold=false, color=C.ink) {
  const q=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0,style:'solid'}});
  q.text=value;
  q.text.style={typeface:'Arial',fontSize:size,bold,color,alignment:'left',verticalAlignment:'top',insets:0,autoFit:'none'};
  return q;
}
function rule(s,y) {s.shapes.add({geometry:'rect',position:{left:56,top:y,width:1168,height:1.2},fill:C.line,line:{fill:'none',width:0}});}
function slide(title, narration, sources, short='') {
  const s=P.slides.add(); s.background.fill='#FFFFFF';
  text(s,title,56,35,1168,60,35,true); rule(s,103);
  if(short) text(s,short,56,118,1168,43,22,false,C.muted);
  text(s,'ABC 2027 Track 1 · Phương pháp và kết quả · 27/10/2026',56,675,1050,22,14,false,C.muted);
  const note=`${narration}\n\nNguồn đối chiếu trong dự án:\n${sources.map(k=>'- '+(SRC[k]??k)).join('\n')}`;
  s.speakerNotes.text=note; notes.push({title,narration,sources:sources.map(k=>SRC[k]??k)});
  return s;
}
function para(s,head,body,x,y,w,h=150) {
  text(s,head,x,y,w,34,26,true,C.blue);
  text(s,body,x,y+43,w,h,25);
}
function callout(s,body,y=595) {text(s,body,56,y,1168,62,25,true,C.blue);}
function table(s,values,widths,{y=180,h=320,size=24,highlight=-1}={}) {
  const t=s.tables.add({rows:values.length,columns:values[0].length,left:56,top:y,width:1168,height:h,columnWidths:widths,values});
  t.borders.assign({style:'solid',fill:C.line,width:.7});
  t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({fill:'#FFFFFF',textStyle:{typeface:'Arial',fontSize:size,color:C.ink},margins:{left:12,right:12,top:9,bottom:9}});
  for(let r=0;r<values.length;r++) {
    t.rows[r].height=h/values.length;
    for(let c=0;c<values[0].length;c++) {
      const cell=t.getCell(r,c);
      cell.text.style={typeface:'Arial',fontSize:size,color:r===highlight?C.blue:C.ink,bold:r===0||r===highlight,verticalAlignment:'middle'};
      if(r===0) cell.fill=C.pale;
    }
  }
  tableOwners.push(P.slides.items.length);
  return t;
}

// 01
{
const s=slide('Phát hiện khoảng té ngã từ tín hiệu radar',
'Hãy hình dung ta nhận một bản ghi radar dài, trong đó có nhiều hoạt động liên tiếp. Ta chưa biết cú té xuất hiện ở đâu. Hệ thống phải vừa tìm được cú té, vừa chỉ ra thời điểm bắt đầu và kết thúc. Phương pháp hiện tại dùng CNN–TCN, thêm một nhánh đặc trưng ngữ cảnh, rồi kết hợp sáu mô hình. Điểm tốt nhất đã xác minh là 0,83204 trên validation. Đây là kết quả phát triển mô hình, chưa phải kết quả test độc lập.', ['data','export']);
text(s,'Bài toán định vị sự kiện trên stream liên tục',56,142,1168,48,29,true,C.blue);
table(s,[['Thành phần','Nội dung'],['Đầu vào','Ba radar UWB, 50 frame/giây, 368 bin mỗi radar'],['Đầu ra','Các khoảng [t_start, t_end) kèm score'],['Phương pháp','CNN–TCN, đặc trưng ngữ cảnh và ensemble 6 mô hình'],['Kết quả','Mean event F1 = 0,83204 trên validation development']], [240,928],{y:218,h:305,size:25});
text(s,'Thuyết minh theo thứ tự: dữ liệu, tiền xử lý, học mô hình, suy luận và đánh giá.',56,563,1168,70,25);
}
// 02
{
const s=slide('Một stream chứa những gì?',
'Một stream là chuỗi frame xếp theo thời gian. Mỗi frame chứa tín hiệu của ba radar, mỗi radar có 368 giá trị theo bin trễ hoặc khoảng cách. Cứ 20 mili giây có một frame mới. Các stream của bài toán được xây dựng từ các đoạn nguồn, có nhiều hoạt động và có thể có nhiều lần té. Mô hình phải đọc cả nền hoạt động thường ngày. Các bin không phải 368 hành động, cũng không thể tự quy đổi sang mét nếu thiếu thông tin hiệu chuẩn.',['data','prep']);
para(s,'Trục thời gian','50 Hz: mỗi frame cách nhau 0,02 giây.\nMột stream có nhiều hoạt động liên tiếp và có thể chứa nhiều cú té.',56,153,550,180);
para(s,'Bên trong một frame','3 radar: 29171, 29444, 30722.\nMỗi radar có 368 bin tín hiệu CIR.\nH5 lưu mảng có dạng (3, T, 368).',674,153,550,180);
table(s,[['Khái niệm','Cách hiểu'],['Frame','Một lát cắt tín hiệu tại một thời điểm'],['Window','Đoạn ngắn trích từ stream để đưa vào mô hình'],['Event','Một khoảng té có thời điểm bắt đầu và kết thúc']], [250,918],{y:381,h:206,size:24});
}
// 03
{
const s=slide('Dữ liệu và nhãn tham chiếu',
'Ta giữ nguyên split chính thức: 13 stream train và 5 stream validation. Số lần té được chấm là 186 ở train và 67 ở validation. Các event có cờ ignore vẫn tồn tại trong dữ liệu, nhưng pipeline tốt nhất che chúng khỏi loss theo quy tắc đã định. Mô hình chỉ dự đoán té hoặc ngoài té. Chute01 đến Chute04 là nhóm con dùng phân tích lỗi, không phải bốn đầu ra phân loại của hệ thống. Tập train chỉ có khoảng 1,62 phần trăm frame positive nên bài toán mất cân bằng rõ rệt.',['data','prep']);
table(s,[['Tập','Stream','Thời lượng','Té được chấm','Ignored'],['Train','13','6,1819 giờ','186','173'],['Validation','5','2,0488 giờ','67','52']], [218,150,250,300,250],{y:153,h:190,size:25});
para(s,'Nhãn cho từng frame','1: té được chấm.\n0: ngoài vùng té.\n−1: bỏ khỏi loss, gồm ignored ±2 giây.',56,390,560,160);
para(s,'Mức mất cân bằng trên train','93,94% negative, 1,62% positive.\n4,44% frame bị mask.\nChute01–04 chỉ dùng phân tích theo nhóm.',674,390,550,160);
}
// 04
{
const s=slide('Định vị sự kiện và cách tính điểm',
'Dự đoán có té thôi chưa đủ. Khoảng dự đoán còn phải khớp đủ tốt với khoảng tham chiếu. Temporal IoU lấy độ dài giao chia cho độ dài hợp. Trong ví dụ minh họa này, khoảng chuẩn từ 10 đến 12 giây và dự đoán từ 10,5 đến 12,5 giây cho tIoU bằng 0,6. Điểm chính lấy trung bình F1 ở ba ngưỡng 0,1, 0,3 và 0,5. F1 tổng hợp khả năng tìm đủ event và hạn chế báo giả. Ta gộp event toàn validation trước khi tính điểm.',['eval']);
para(s,'Độ khớp theo thời gian','tIoU = thời lượng giao / thời lượng hợp\n\nVí dụ minh họa:\nGT [10; 12], dự đoán [10,5; 12,5]\ntIoU = 1,5 / 2,5 = 0,60',56,158,568,250);
para(s,'Chỉ số chính','F1 = 2TP / (2TP + FP + FN)\n\nMean event F1 = trung bình F1 tại\ntIoU 0,1 / 0,3 / 0,5.\nMỗi GT chỉ ghép tối đa một dự đoán.',674,158,550,250);
callout(s,'0,83204 là mean event F1; không diễn giải thành “83,2% mọi hành động đều đúng”.',516);
text(s,'TP: té khớp đúng. FP: báo giả. FN: té bị bỏ sót.',56,597,1168,45,23,false,C.muted);
}
// 05
{
const s=slide('Quy trình xử lý tổng thể',
'Ta đi qua sáu công đoạn. Đầu tiên đọc stream. Sau đó tạo hai kênh biến đổi tín hiệu và chuẩn hóa bằng thống kê chỉ lấy từ train. Các cửa sổ tám giây đi vào nhóm mô hình, với phần bốn giây ở giữa dùng làm dự đoán chính. Nhóm context có thêm các thống kê mô tả tín hiệu trước và sau. Ta ghép xác suất theo frame, giải mã thành các khoảng event, rồi bổ sung một số ứng viên context theo quy tắc cố định. Cuối cùng xuất CSV và chấm bằng evaluator chính thức.',['prep','model','context','fusion','export']);
table(s,[['Bước','Thao tác','Sản phẩm'],['1','Đọc stream H5','CIR theo thời gian'],['2','EMA, sai phân, RMS và asinh','2 kênh tín hiệu mỗi radar'],['3','Cửa sổ 8 giây, CNN–TCN','Xác suất té từng frame'],['4','Ghép 4 mô hình cũ và 2 context','Xác suất ensemble toàn stream'],['5','Giải mã E35 và bổ sung event context','Danh sách khoảng té'],['6','Xuất CSV, matching và chấm điểm','Mean event F1']], [118,600,450],{y:150,h:425,size:24});
callout(s,'Nhãn và metadata nguồn không đi vào đầu vào suy luận của mô hình.',606);
}
// 06
{
const s=slide('Tiền xử lý: hai cách nhìn chuyển động',
'Tín hiệu gốc có cả thành phần nền và chuyển động. EMA tạo một nền cập nhật chậm với hằng số thời gian ba giây. Lấy tín hiệu hiện tại trừ nền này tạo kênh residual. Kênh còn lại lấy frame hiện tại trừ frame liền trước, nên nhấn mạnh thay đổi nhanh. Hai kênh bổ sung nhau, không phải hai phép đo vật lý độc lập. Ta tính chúng liên tục trên cả stream rồi mới chia window, tránh tạo biên giả ở đầu từng cửa sổ. EMA giảm ảnh hưởng thành phần tĩnh, nhưng không bảo đảm xóa mọi nhiễu hay khác biệt phòng.',['prep']);
para(s,'Kênh 1: EMA residual','bₜ = (1 − α)bₜ₋₁ + αxₜ\nrₜ = xₜ − bₜ\n\nNền b thay đổi chậm, τ = 3 giây.\nResidual biểu diễn sai khác với nền.',56,163,560,250);
para(s,'Kênh 2: frame difference','dₜ = xₜ − xₜ₋₁\n\nSai phân nhấn mạnh thay đổi\ngiữa hai frame cách nhau 20 ms.\nFrame đầu có sai phân bằng 0.',674,163,550,250);
callout(s,'Tính liên tục theo stream. Chỉ khởi tạo lại trạng thái tại đầu stream.',531);
text(s,'α = 1 − exp[−1 / (50 × 3)] ≈ 0,00664',56,601,1168,40,24,false,C.muted);
}
// 07
{
const s=slide('Chuẩn hóa biên độ bằng dữ liệu train',
'Các radar và các kênh có thang biên độ khác nhau. RMS tạo một thước đo điển hình cho từng radar và từng kênh, tổng cộng sáu giá trị. Ta chỉ fit RMS trên train, sau đó giữ cố định cho validation và test. Phép asinh giữ dấu của tín hiệu, gần tuyến tính khi giá trị nhỏ và nén các giá trị lớn. Nhờ vậy mạng bớt bị một kênh có biên độ lớn chi phối. Đây là biến đổi thang đo, không phải một thuật toán khẳng định đã loại nhiễu.',['prep']);
text(s,'Đầu vào chuẩn hóa: z = asinh(feature / RMS_train)',56,157,1168,55,30,true,C.blue);
table(s,[['Radar','RMS residual','RMS sai phân'],['29171','2,479684 × 10⁻⁴','3,305535 × 10⁻⁵'],['29444','2,804433 × 10⁻⁴','1,048838 × 10⁻⁴'],['30722','2,989633 × 10⁻⁴','1,155361 × 10⁻⁴']], [260,454,454],{y:251,h:239,size:25});
text(s,'Fit trên train. Áp dụng nguyên các giá trị này khi validation và inference.',56,533,1168,62,26);
text(s,'Cache sau tiền xử lý: (T, 3 radar, 2 kênh, 368 bin).',56,607,1168,38,24,false,C.muted);
}
// 08
{
const s=slide('Cửa sổ 8 giây và vùng dự đoán trung tâm',
'Ta không đưa nguyên một stream dài vào GPU cùng lúc. Mỗi lần mạng nhìn tám giây, nhưng chỉ chịu trách nhiệm cho bốn giây ở giữa. Hai giây bên trái và bên phải cung cấp ngữ cảnh. Khi suy luận, ta trượt phần trung tâm từng bốn giây và nối các phần này theo đúng thời gian. Mỗi frame thật được giữ một lần. Ở hai mép stream, phần thiếu dùng zero padding. Với context features dùng cả tương lai, toàn pipeline hiện tại là offline, chưa phải một hệ cảnh báo causal tức thì.',['model','decode','context']);
table(s,[['Đoạn trong cửa sổ','Thời lượng','Số frame','Vai trò'],['Ngữ cảnh trước','2 giây','100','Giúp hiểu diễn biến trước'],['Vùng trung tâm','4 giây','200','Tính loss và giữ dự đoán'],['Ngữ cảnh sau','2 giây','100','Giúp hiểu diễn biến sau']], [330,200,170,468],{y:164,h:267,size:24,highlight:2});
text(s,'Tensor mỗi batch: B × 3 × 2 × 400 × 368',56,473,1168,46,29,true,C.blue);
text(s,'Inference bước trượt 200 frame. Ghép các core thành xác suất toàn stream.',56,541,1168,74,25);
}
// 09
{
const s=slide('CNN trích đặc trưng cho từng radar',
'Có thể hiểu CNN là bộ lọc học được, tìm những cấu trúc tín hiệu hữu ích. Cùng một bộ CNN xử lý cả ba radar, thay vì học ba bộ lọc riêng. Các lớp giảm chiều range mạnh hơn chiều thời gian. Sau pooling, mỗi radar còn 32 kênh với bốn vị trí range đại diện. Ghép ba radar tạo 384 đặc trưng cho mỗi frame rồi nén xuống 96. Các đặc trưng này do mạng học, không nên diễn giải trực tiếp thành tư thế như đang đứng hay đang nằm nếu chưa có kiểm chứng.',['model']);
table(s,[['Khối','Kênh vào / ra','Kernel','Stride thời gian / range'],['Conv2D + GELU','2 / 12','3 × 9','1 / 4'],['Conv2D + GELU','12 / 24','3 × 7','1 / 4'],['Conv2D + GELU','24 / 32','1 × 5','1 / 2'],['Average pooling','32','Giữ thời gian','Range còn 4 vị trí']], [370,250,200,348],{y:153,h:308,size:23});
text(s,'Ghép radar: 3 × 32 × 4 = 384 đặc trưng/frame.',56,505,1168,44,28,true,C.blue);
text(s,'Conv1D kernel 1 nén 384 xuống 96 đặc trưng, sau đó đưa vào TCN.',56,568,1168,74,25);
}
// 10
{
const s=slide('TCN học diễn biến theo thời gian',
'Một frame riêng lẻ có thể rất giống hoạt động thường ngày. TCN nhìn chuỗi đặc trưng để học cách tín hiệu thay đổi. Dilation là khoảng cách giữa các điểm mà bộ lọc nhìn tới. Ta dùng năm mức 1, 2, 4, 8 và 16 để tổng hợp diễn biến ở nhiều khoảng thời gian. Mỗi block có hai convolution và đường cộng residual giúp tối ưu dễ hơn. Đầu cuối tạo một logit cho mỗi frame rồi sigmoid thành xác suất. Base model có 327.213 tham số, chưa tính nhánh context bổ sung.',['model']);
para(s,'Bên trong một residual block','Channel LayerNorm, Conv1D kernel 3\nGELU và dropout\nLặp lại cụm trên lần thứ hai\nCộng lại đặc trưng đầu vào của block',56,166,560,238);
para(s,'Chuỗi năm block','Dilation: 1, 2, 4, 8, 16\nGiữ 96 kênh đặc trưng.\n\nHead: chuẩn hóa, Conv1D 96 / 1.\nSigmoid cho p(t) tại từng frame.',674,166,550,238);
callout(s,'CNN tìm mẫu tín hiệu. TCN học diễn biến của các mẫu đó theo thời gian.',531);
text(s,'Base CNN–TCN: 327.213 tham số. Dropout = 0,15.',56,609,1168,34,24,false,C.muted);
}
// 11
{
const s=slide('Huấn luyện mô hình từ đầu',
'Mỗi epoch lấy 2.048 cửa sổ. Một nửa được chọn quanh các event evaluable để mạng nhìn thấy đủ positive. Nửa còn lại lấy đều theo stream-time, nên vẫn có thể chứa té. Loss chỉ tính trên core và bỏ các frame mask. Positive weight là trọng số phạt khi dự đoán sai frame té. Tăng nó không đảm bảo F1 tăng vì có thể làm nhiều báo giả hơn. Các mô hình khởi tạo ngẫu nhiên theo seed đã chốt. Train không dùng validation trong loss, nhưng validation dùng chọn checkpoint nên điểm báo cáo vẫn là development.',['train','members','contextTrain']);
table(s,[['Thành phần','Thiết lập'],['Lấy mẫu','2.048 window/epoch, batch 8, 256 batch/epoch'],['Tỷ lệ lấy mẫu','50% quanh event evaluable, 50% uniform'],['Loss','BCE có positive weight, mask −1, chỉ core 4 giây'],['Optimizer','AdamW, weight decay 10⁻⁴, gradient clip 5'],['Learning rate','3 × 10⁻⁴ xuống 3 × 10⁻⁵, warmup 2 epoch'],['Thời gian train','Tối đa 30 epoch mỗi mô hình']], [270,898],{y:153,h:402,size:24});
callout(s,'Validation dùng chọn checkpoint, không dùng cập nhật trọng số.',599);
}
// 12
{
const s=slide('Sáu mô hình trong cấu hình cuối',
'Ensemble cuối có hai gia đình mô hình. Bốn mô hình cũ cùng kiến trúc nhưng khác seed hoặc positive weight. Hai mô hình context thêm nhánh đặc trưng ngữ cảnh và dùng positive weight một. Bảng ghi trọng số xác suất cuối cùng của từng thành viên. Tổng bốn mô hình cũ chiếm 75 phần trăm, hai context chiếm 25 phần trăm. Seed thay đổi khởi tạo và thứ tự lấy mẫu, không phải một tín hiệu đầu vào. Nhóm cũ có early stopping, còn context chạy 30 epoch và giữ checkpoint tốt nhất theo D08.',['members','contextTrain','export']);
table(s,[['Nhóm','Seed','Positive weight','Trọng số blend'],['CNN–TCN cũ','3407','1,0','0,1875'],['CNN–TCN cũ','2027','1,5','0,1875'],['CNN–TCN cũ','3407','2,0','0,1875'],['CNN–TCN cũ','2027','1,0','0,1875'],['CNN–TCN + context','2027','1,0','0,1250'],['CNN–TCN + context','3407','1,0','0,1250']], [420,210,268,270],{y:153,h:401,size:24});
text(s,'Cùng dropout 0,15. Các thành viên giữ checkpoint tốt nhất theo quy trình chọn đã chốt.',56,591,1168,66,24);
}
// 13
{
const s=slide('Nhánh context: 129 đặc trưng mỗi frame',
'Nhánh context bổ sung những phép đo do ta thiết kế, nhưng tính trực tiếp từ tín hiệu chứ không từ nhãn. Ví dụ, năng lượng nằm ở vùng range nào, phân bố tập trung hay trải rộng, radar nào ghi nhận nhiều chuyển động hơn. Ta còn so sánh trước và sau ở các khoảng một, hai và bốn giây. Điều này cung cấp thông tin diễn biến mà mô hình nhỏ có thể chưa học đủ. Tất cả scaler được fit chỉ trên train. Các feature không chứng minh một nguyên nhân vật lý cụ thể của cú té.',['context']);
table(s,[['Nhóm đặc trưng','Số chiều','Ý nghĩa'],['Log năng lượng theo 4 dải range','24','Mức năng lượng của từng radar/kênh'],['Entropy theo range','6','Mức phân tán của tín hiệu'],['Tỷ phần chuyển động theo radar','3','Radar nào đóng góp nhiều hơn'],['Ngữ cảnh tại 1 / 2 / 4 giây','96','So sánh chuyển động và profile trước/sau'],['Tổng','129','Một vector đặc trưng cho mỗi frame']], [515,150,503],{y:153,h:340,size:23,highlight:5});
text(s,'Ngữ cảnh gồm tỷ lệ năng lượng, đổi profile, phương sai, tương quan radar và độ phủ.',56,526,1168,75,25);
text(s,'Chuẩn hóa mean/std trên train, clip trong [−8, 8]. Không dùng nhãn để tính feature.',56,615,1168,36,22,false,C.muted);
}
// 14
{
const s=slide('Ghép ngữ cảnh vào CNN–TCN',
'Ta giữ nhánh radar đã có, đồng thời mã hóa vector 129 chiều bằng một mạng nhỏ. Mạng context giảm xuống 32 chiều, qua hai temporal block dilation một và hai, rồi chiếu lên 96 chiều cho tương thích với nhánh radar. Hai nhánh cộng ở không gian đặc trưng với một hệ số g học được, khởi tạo 0,1. Sau đó cùng đi qua TCN chính và head dự đoán. Vì vậy context bổ sung thông tin vào mô hình chứ không thay toàn bộ hệ cũ.',['contextModel','context']);
para(s,'Nhánh radar','Cửa sổ radar đã chuẩn hóa\nCNN dùng chung cho 3 radar\nGhép và nén thành 96 đặc trưng/frame',56,166,560,170);
para(s,'Nhánh context','129 đặc trưng/frame\nConv1D 129 / 32, GELU\n2 temporal block, dilation 1 và 2\nChuẩn hóa, Conv1D 32 / 96',674,166,550,190);
text(s,'F_kết_hợp = F_radar + g × F_context',56,424,1168,54,31,true,C.blue);
text(s,'g là hệ số học được, khởi tạo bằng 0,1.\nĐặc trưng kết hợp đi vào TCN chính và head dự đoán té.',56,505,1168,91,26);
}
// 15
{
const s=slide('Ghép xác suất của sáu mô hình',
'Mỗi mô hình tạo một đường xác suất theo thời gian. Ta lấy trung bình bốn đường của nhóm cũ, trung bình hai đường của nhóm context, rồi trộn hai trung bình với tỷ lệ 75/25. Đây là phối hợp mềm ở mức frame, không phải bỏ phiếu nhãn cứng. Lợi ích kỳ vọng là các mô hình bù cho sai số riêng của nhau. Tuy nhiên lấy trung bình cũng có thể làm yếu đỉnh xác suất của event chỉ một nhóm nhìn thấy. Vì thế pipeline còn có nhánh bổ sung event độc lập ở bước sau.',['export']);
text(s,'P_cũ = trung bình xác suất của 4 mô hình CNN–TCN',56,170,1168,65,29);
text(s,'P_context = trung bình xác suất của 2 mô hình context',56,274,1168,65,29);
text(s,'P_blend = 0,75 × P_cũ + 0,25 × P_context',56,384,1168,65,32,true,C.blue);
text(s,'Một đường xác suất chung để tìm các event chính.\nGiữ riêng P_context để đề xuất event bổ sung.',56,505,1168,100,27);
}
// 16
{
const s=slide('Suy luận trên toàn bộ stream',
'Khi chạy thực tế, hệ thống không biết vị trí té và không dùng GT để cắt các đoạn cần xem. Nó duyệt grid cố định trên cả stream. Mỗi window trả xác suất cho core. Ghép các core theo đúng chỉ số frame tạo đường xác suất liên tục dài T. Các member phải có cùng stream, số frame và căn thời gian trước khi ensemble. Chỉ sau bước này ta mới giải mã thành event. Cách làm này bảo đảm cả nền dài giữa những lần té cũng tham gia đánh giá báo giả.',['decode','export','notebooks/cells/latest083_inference.py']);
table(s,[['Bước','Cách thực hiện'],['Duyệt cửa sổ','Grid cố định, mỗi bước giữ 200 frame trung tâm'],['Ghép thời gian','Mỗi frame thật xuất hiện đúng một lần trong các core'],['Căn các mô hình','Cùng stream ID, số frame và trục thời gian'],['Tạo xác suất','Lấy trung bình theo trọng số trên từng frame'],['Tạo event','Chạy decoder trên toàn đường xác suất']], [310,858],{y:166,h:335,size:25});
callout(s,'Không cắt input theo vị trí té đã biết. Hệ thống phải tìm trong toàn stream.',564);
}
// 17
{
const s=slide('Giải mã xác suất thành khoảng té',
'Decoder trước tiên tìm các đoạn liên thông mà xác suất đạt ngưỡng thấp. Chỉ giữ đoạn có ít nhất một điểm đạt ngưỡng cao. Sau đó gộp các đoạn gần nhau và bỏ đoạn quá ngắn. Trong triển khai offline này, đoạn có thể bắt đầu trước thời điểm chạm ngưỡng cao. E35 áp lên blend để tạo event chính, còn D08 áp lên context để tạo ứng viên bổ sung. Score ban đầu là xác suất trung bình trong event. Các ngưỡng trong bảng là cấu hình đã chốt, không tự điều chỉnh theo nhãn của một stream mới.',['decode','fusion']);
table(s,[['Decoder','High','Low','Gap gộp','Dài tối thiểu'],['E35 trên blend','0,80','0,30','0,40 giây','0,20 giây'],['D08 trên context','0,35','0,20','0,20 giây','0,60 giây']], [360,170,170,234,234],{y:157,h:190,size:24});
text(s,'1. Tìm đoạn p ≥ low, giữ đoạn có max(p) ≥ high.\n2. Gộp các đoạn đủ gần nhau theo merge gap.\n3. Bỏ đoạn ngắn hơn minimum duration.\n4. Tính score từ xác suất trung bình trong khoảng.',56,390,1168,211,27);
}
// 18
{
const s=slide('Bổ sung event từ nhánh context',
'Các event chính từ blend E35 tạo anchor. Ta giữ nguyên chúng, xét thêm các event context D08 theo thứ tự score. Ứng viên phải không chồng thời gian với anchor hoặc ứng viên đã nhận trước đó. Ngoài ra cả hai context member đều phải có ít nhất 20 phần trăm frame trong đoạn đạt xác suất 0,35. Cuối cùng xếp mọi anchor trước rescue bằng cách đổi thang score. Đây là score phục vụ thứ tự matching, không phải xác suất đã hiệu chuẩn. Trên validation, quy tắc này thêm ba TP và ba FP tại tIoU 0,3 so với blend E35.',['fusion','export','data']);
table(s,[['Bước','Quy tắc cố định'],['Event chính','Giữ các event từ P_blend với decoder E35'],['Ứng viên bổ sung','Lấy từ P_context với decoder D08'],['Kiểm tra thời gian','Không chồng anchor hoặc ứng viên đã nhận'],['Kiểm tra đồng thuận','Cả 2 context member có ≥20% frame đạt p ≥ 0,35'],['Thứ tự score','Anchor xếp trước rescue khi evaluator ghép event']], [300,868],{y:156,h:345,size:24});
callout(s,'So với blend E35: thêm 3 TP và 3 FP tại tIoU 0,3 trên validation.',553);
text(s,'Tên cấu hình trong code: blend_rescue_dual_moderate.',56,620,1168,32,22,false,C.muted);
}
// 19
{
const s=slide('Evaluator chính thức và vùng ignored',
'Ta cần phân biệt mask khi train và ignore khi chấm điểm. Khi train, mask khiến frame không đóng góp vào loss. Khi chấm, evaluator ưu tiên ghép prediction với event evaluable trước, theo score giảm dần và ràng buộc một-một. Sau đó mới xét prediction chưa ghép có chồng vùng ignored mở rộng hai giây hay không. Nếu có thì prediction đó bị loại khỏi việc tính FP theo quy tắc evaluator. Những prediction chưa ghép còn lại là FP. Việc một prediction nằm gần ignored không cho phép bỏ qua bước ghép evaluable trước.',['eval','prep']);
para(s,'Trong huấn luyện','Bỏ loss tại vùng ignored ±2 giây.\nPositive evaluable ưu tiên nếu chồng vùng.\n\nPipeline tốt nhất không dùng ignored\nlàm positive bổ sung trong loss.',56,164,560,250);
para(s,'Trong đánh giá','Ghép evaluable trước, theo score.\nMỗi GT và prediction dùng tối đa một lần.\nPrediction chưa ghép trong vùng ignore\nđược loại theo evaluator.\nPhần chưa ghép còn lại tạo FP và FN.',674,164,550,250);
callout(s,'Điểm dựa trên event toàn validation; không lấy trung bình F1 từng stream.',546);
}
// 20
{
const s=slide('Các mốc kết quả trên validation',
'Bảng này tổng hợp các mốc phát triển, không phải một ablation kiểm soát duy nhất. Sample energy chính thức đạt khoảng 0,315. Baseline CNN–TCN đạt 0,72. Chỉ đổi decoder sang D08 đã lên 0,75058. Ensemble bốn mô hình cùng decoder được chọn đạt 0,81771. Hệ cuối có context và event rescue đạt 0,83204. So với mốc 0,81771, mức tăng là khoảng 1,43 điểm phần trăm F1. Ta đã thử nhiều cấu hình trên validation nên không thể coi đây là ước lượng test hoàn toàn độc lập.',['report','data']);
table(s,[['Mốc phát triển','Mean event F1','TP / FP / FN @0,3'],['Energy sample chính thức','0,31509','34 / 100 / 33'],['Baseline epoch 12','0,72000','55 / 28 / 12'],['Baseline + D08','0,75058','55 / 21 / 12'],['Ensemble 4 mô hình + E35','0,81771','53 / 8 / 14'],['6 mô hình + event rescue','0,83204','55 / 7 / 12']], [628,250,290],{y:153,h:363,size:24,highlight:5});
callout(s,'Tăng 1,43 điểm phần trăm F1 so với mốc ensemble 0,81771.',554);
text(s,'Tất cả là validation development sau chọn checkpoint/cấu hình. Chưa có điểm test độc lập.',56,620,1168,31,21,false,C.muted);
}
// 21
{
const s=slide('Đóng góp của ghép mô hình và event rescue',
'Đây là bảng so sánh trực tiếp các đầu ra từ sáu checkpoint trong notebook hiện tại. Context riêng tìm được 61 trong 67 cú té ở ngưỡng 0,3 nhưng có 16 báo giả. Blend E35 giảm FP xuống bốn, đồng thời bỏ sót nhiều hơn. Event rescue bổ sung một phần các event mà blend bỏ qua, đưa TP lên 55 và FP lên bảy. Chỉ số chính tăng lên 0,83204. F1 ở ngưỡng 0,5 không cao nhất trong bảng, nên cải thiện chỉ số tổng không đồng nghĩa mọi khía cạnh đều tăng.',['data','export']);
table(s,[['Cấu hình','Mean F1','F1@0,1','F1@0,3','F1@0,5','TP / FP / FN'],['4 cũ + E35','0,81771','0,87500','0,82812','0,75000','53 / 8 / 14'],['2 context + D08','0,81944','0,90278','0,84722','0,70833','61 / 16 / 6'],['Blend + E35','0,82385','0,87805','0,84553','0,74797','52 / 4 / 15'],['Blend + rescue','0,83204','0,89922','0,85271','0,74419','55 / 7 / 12']], [330,158,158,158,158,206],{y:164,h:321,size:22,highlight:4});
text(s,'Hệ cuối tại tIoU 0,3: precision 88,71%, recall 82,09%, báo giả 3,42 lần/giờ.',56,528,1168,85,27,true,C.blue);
text(s,'TP / FP / FN trong bảng tính tại tIoU 0,3.',56,623,1168,30,22,false,C.muted);
}
// 22
{
const s=slide('Những lỗi còn lại của hệ tốt nhất',
'Kết quả tổng chưa phản ánh đầy đủ sự khác nhau giữa các nhóm té. Ở ngưỡng 0,3, Chute04 chỉ nhận được sáu trong 14 event, thấp hơn ba nhóm còn lại. Tổng cộng vẫn còn 12 FN và bảy FP. Một phần lỗi có thể nằm ở việc không tạo được event, một phần ở biên không khớp, hoặc ở quy tắc chọn event. Những giả thuyết như thiếu tín hiệu hay ảnh hưởng tư thế vẫn cần kiểm chứng riêng. Không thể suy ra nguyên nhân vật lý chỉ từ xác suất thấp hay đồ thị hình học.',['report','notebooks/cells/event_fusion_analysis.py']);
table(s,[['Nhóm té','GT evaluable','TP tại 0,3','Recall'],['Chute01','14','13','92,86%'],['Chute02','19','18','94,74%'],['Chute03','20','18','90,00%'],['Chute04','14','6','42,86%']], [350,250,250,318],{y:159,h:305,size:25,highlight:4});
callout(s,'Chute04 vẫn là nhóm khó nhất. Hệ cuối còn 12 FN và 7 FP tại tIoU 0,3.',514);
text(s,'Phân tích lỗi cần tách: thiếu event, lệch biên và báo giả. Chưa kết luận nguyên nhân vật lý.',56,602,1168,53,24);
}
// 23
{
const s=slide('Phạm vi kết luận và khả năng tái lập',
'Điểm mạnh của quy trình là có notebook train từ đầu, có checkpoint và có bundle inference cùng các giá trị chuẩn hóa. Nhưng vẫn có giới hạn quan trọng. Validation chỉ có 67 cú té và đã tham gia nhiều vòng chọn mô hình. Do đó cần một tập test độc lập để đo khả năng tổng quát cuối cùng. Pipeline dùng ngữ cảnh tương lai nên mang tính offline. Seed và checkpoint giúp tái lập, nhưng kernel CUDA adaptive pooling hiện dùng có cảnh báo không hoàn toàn deterministic, nên chạy lại không bảo đảm giống từng bit.',['data','export','report']);
para(s,'Những điều đã kiểm chứng','Train từ đầu 4 mô hình cũ + 2 context.\nGiữ nguyên split và evaluator chính thức.\nFit RMS/scaler chỉ trên train.\nBundle sáu checkpoint nạp lại thành công.',56,162,560,260);
para(s,'Những giới hạn cần ghi rõ','Validation đã dùng chọn cấu hình.\n67 cú té evaluable còn khá ít.\nChưa có test score độc lập.\nCó dùng ngữ cảnh tương lai.\nCUDA có thể khác biệt khi chạy lại.',674,162,550,260);
callout(s,'0,83204 là mốc development của dự án, chưa phải bằng chứng SOTA độc lập.',547);
}
// 24
{
const s=slide('Pipeline hiện tại và sản phẩm cuối',
'Tóm lại, ta xử lý một stream radar dài bằng các cửa sổ có ngữ cảnh, học xác suất té theo frame, ghép sáu mô hình rồi biến đường xác suất thành các event. Nhánh context và rescue giúp bổ sung một phần sự kiện còn thiếu. Sản phẩm cuối là CSV đúng các trường mà bài toán yêu cầu. Notebook 04 là bản train đầy đủ của recipe tốt nhất, còn bundle có sáu checkpoint, scaler, cấu hình decoder, inference và evaluator. Việc nạp bundle không cần train lại. Ta chưa gửi submission và chưa báo điểm test.',['data','export']);
table(s,[['Thành phần','Sản phẩm đã có'],['Huấn luyện đầy đủ','04_latest_083204_train.ipynb'],['Inference','Sáu checkpoint + RMS/scaler + cấu hình giải mã'],['Đầu ra','CSV: stream_id, t_start, t_end, score'],['Đánh giá đã xác minh','Mean event F1 = 0,83204 trên validation']], [310,858],{y:159,h:290,size:24});
text(s,'Tín hiệu theo thời gian cung cấp bằng chứng.\nCNN–TCN và context học khả năng té.\nDecoder và event rescue quyết định các khoảng cuối cùng.',56,494,1168,131,27,true,C.blue);
}

for(let i=0;i<P.slides.items.length;i++) text(P.slides.items[i],`${i+1}/${P.slides.items.length}`,1158,675,66,22,16,false,C.ink);
await fs.writeFile(path.join(OUT,'thuyet_minh_vi.md'), '# Thuyết minh phương pháp ABC 2027 Track 1\n\nBản slide cơ bản, 24 trang. Số liệu chốt ngày 27/10/2026.\n\n'+notes.map((n,i)=>`## Slide ${i+1}. ${n.title}\n\n${n.narration}\n\nNguồn: ${n.sources.map(v=>'`'+v+'`').join(', ')}\n`).join('\n'), 'utf8');
await fs.writeFile(path.join(BUILD,'requirements.json'),JSON.stringify({requiredNativeTableOwnerSlides:[...new Set(tableOwners)],slideCount:P.slides.items.length},null,2));
await (await PresentationFile.exportPptx(P)).save(path.join(BUILD,'candidate.pptx'));
for(let i=0;i<P.slides.items.length;i++) {
 const png=await P.export({slide:P.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(BUILD,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
 console.log(`Rendered ${i+1}/${P.slides.items.length}`);
}
console.log(`Draft: ${path.join(BUILD,'candidate.pptx')}`);
