export async function rewrite(presentation, fs) {
  const original = [...presentation.slides.items];
  if (original.length !== 29) throw new Error('Expected the original 29-page report');
  const FONT = 'Times New Roman';
  const ROOT = 'C:/workspace/project/ABC2027/reports/eda/2026-10-21';
  const BLACK = '#111111';
  const added = new Map();
  const titleById = new Map();
  const notesById = new Map();
  const copy = [];
  const records=(await presentation.inspect({kind:'textbox,shape,table',limit:1000,maxChars:400000})).ndjson.split('\n').filter(Boolean).map(JSON.parse);
  const shapesBySlide=new Map(original.map((s,i)=>[s.id,records.filter(r=>r.slideIndex===i&&(r.kind==='shape'||r.kind==='textbox')).map(r=>r.id)]));
  const tablesBySlide=new Map(original.map((s,i)=>[s.id,records.filter(r=>r.slideIndex===i&&r.kind==='table').map(r=>r.id)]));
  function text(s, value, x, y, w, h, size=25, bold=false, color=BLACK, align='left') {
    const q=s.shapes.add({geometry:'textbox',name:value.slice(0,70),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    q.text=value;
    q.text.style={typeface:FONT,fontSize:size,bold,color,alignment:align,verticalAlignment:'top',autoFit:'none',insets:0,wrap:'square'};
    return q;
  }
  function clearShapes(s) {
    const ids=shapesBySlide.get(s.id)||[];
    if(ids.length)presentation.delete(ids);
  }
  function clearTables(s) {
    const ids=tablesBySlide.get(s.id)||[];
    if(ids.length)presentation.delete(ids);
  }
  function frame(s,title) {
    clearShapes(s);
    s.background.fill='#FFFFFF';
    titleById.set(s.id,title);
    text(s,'KHẢO SÁT DỮ LIỆU UWB CHO PHÁT HIỆN TÉ NGÃ',64,28,1152,32,23,true,BLACK,'center');
    text(s,title,64,82,1152,42,30,true);
    s.shapes.add({geometry:'line',position:{left:64,top:130,width:1152,height:0},line:{fill:'#777777',width:1}});
    text(s,'ABC2027 - Khảo sát dữ liệu ngày 21/10/2026',64,688,1050,20,15,false,'#555555');
    text(s,'',1165,686,50,22,16,false,'#555555','right');
  }
  function table(s,values,{y=170,h=330,widths=[610,271,271],size=25}={}) {
    clearTables(s);
    const t=s.tables.add({rows:values.length,columns:values[0].length,left:64,top:y,width:1152,height:h,values,columnWidths:widths});
    t.styleOptions={headerRow:false,bandedRows:false};
    t.borders.assign({fill:'#888888',width:.7,style:'solid'});
    for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
      const a=t.getCell(r,c);a.fill=r===0?'#EEEEEE':'#FFFFFF';
      a.text.style={typeface:FONT,fontSize:size,bold:r===0,color:BLACK,alignment:c===0?'left':'center',verticalAlignment:'middle',insets:{left:12,right:12,top:8,bottom:8}};
    }
    return t;
  }
  function side(s,heading,observation,interpretation,limit) {
    text(s,heading,850,168,366,76,27,true);
    text(s,observation,850,255,366,220,25);
    text(s,interpretation,850,478,366,132,25,true);
    if(limit)text(s,limit,850,619,366,54,20,false,'#444444');
  }
  function below(s,value) {text(s,value,70,610,740,65,23);}
  function note(s,value,extraSources=[]) {
    const old=s.speakerNotes.text||'';
    const k=old.indexOf('Nguồn:');
    notesById.set(s.id,value+'\n\n'+(k>=0?old.slice(k):'Nguồn:\n'+extraSources.join('\n')));
  }
  function old(n,title){const s=original[n-1];frame(s,title);return s;}
  function add(key,title){const s=presentation.slides.add();frame(s,title);added.set(key,s);return s;}
  function chartLabels(s,{names,categories,axis,legendSize}={}){
    const c=s.charts.items[0];if(!c)return;
    if(categories)c.categories=categories;
    if(names)names.forEach((n,i)=>c.series.getItemAt(i).name=n);
    if(axis)c.yAxis.title={text:axis,textStyle:{fontSize:22,typeface:FONT,fill:BLACK}};
    if(legendSize)Object.assign(c.legend.textStyle,{fontSize:legendSize,typeface:FONT,fill:BLACK});
  }

  let s=old(1,'Mục tiêu khảo sát dữ liệu');
  text(s,'DỮ LIỆU ABC2027 CÓ GÌ?',80,210,1120,60,42,true,BLACK,'center');
  text(s,'Bài toán: tìm lúc bắt đầu và kết thúc của từng lần té\ntrong một chuỗi tín hiệu radar dài.',130,307,1020,95,31,false,BLACK,'center');
  text(s,'18 chuỗi dữ liệu, 3 radar và 478 lần té có nhãn',130,441,1020,50,30,true,BLACK,'center');
  text(s,'Khảo sát này giúp hiểu dữ liệu, phát hiện điểm cần lưu ý\nvà chuẩn bị cách huấn luyện, đánh giá mô hình.',130,517,1020,90,27,false,BLACK,'center');
  text(s,'Chưa huấn luyện mô hình trong giai đoạn khảo sát này.',130,630,1020,30,23,false,'#444444','center');

  s=old(2,'Cấu trúc dữ liệu: ba radar và ba vị trí té');
  table(s,[['Thành phần','Cách hiểu'],['Một chuỗi dữ liệu (stream)','Một file chứa tín hiệu radar theo thời gian'],['Ba radar: 29171, 29444, 30722','Cùng ghi lại một lần té từ các góc quan sát khác nhau'],['Dataset 1, Dataset 2, Dataset 3','Ba vị trí đặt thảm để ghi các lần té'],['Chute01, Chute02, Chute03, Chute04','Bốn mã loại té trong bộ dữ liệu'],['Một khung hình tín hiệu (frame)','Mỗi radar có 368 giá trị, ghi 50 lần mỗi giây']],{widths:[470,682],h:350,size:25});
  text(s,'Một lần té có ba bản ghi radar đồng thời, nhưng chỉ tính là một sự kiện té.',70,549,1130,65,27,true);
  text(s,'Ba vị trí té và ba radar là hai khái niệm riêng. Mỗi vị trí vẫn có đủ ba radar ghi lại.',70,624,1130,45,24);

  s=add('labels','Chuỗi dữ liệu được ghép như thế nào? Nhãn có ý nghĩa gì?');
  text(s,'Ban tổ chức ghép nhiều đoạn ghi sinh hoạt và té thành chuỗi dài. Chỗ hai đoạn gặp nhau được gọi là điểm nối. Hai đoạn chồng nhẹ trong 0,20 giây để chuyển tiếp.',70,163,1130,95,26);
  table(s,[['Từ gặp trong báo cáo','Ý nghĩa'],['Sinh hoạt thường ngày (ADL)','Ví dụ: đi bộ, đọc sách, đánh răng, pha trà'],['Một nhãn té','Khoảng từ lúc bắt đầu té đến lúc nằm ổn định trên sàn'],['Nhãn dùng để chấm (evaluable)','Các lần té mà bộ chấm dùng để tính điểm phát hiện'],['Nhãn bỏ qua khi chấm (ignored)','Vẫn có nhãn té, nhưng có cờ chất lượng thấp hoặc cần xem lại']],{y:285,h:290,widths:[465,687],size:25});
  text(s,'Báo cáo áp dụng chế độ chấm có xét cờ chất lượng. Không tự coi vùng nhãn bị bỏ qua là ví dụ “không té” để huấn luyện.',70,609,1120,65,25,true);
  note(s,'Chuỗi công bố là dữ liệu ghép, không phải toàn bộ một phiên sinh hoạt liên tục. Quy tắc nhãn của tài liệu: từ bắt đầu chuyển động té đến khi ổn định trên sàn, không gồm thời gian nằm sau đó. Trong báo cáo, ignored là hợp các cờ ignore, quality=low và needs_review khi bật --ignore-flagged. Bộ chấm ghép dự đoán với nhãn dùng chấm trước, sau đó bỏ dự đoán chưa ghép nếu chạm vùng bỏ qua mở rộng 2 giây mỗi phía.', ['C:/workspace/project/ABC2027/data/README.md','C:/workspace/project/ABC2027/data/src/abc2027/evaluate.py']);

  s=old(3,'Quá trình khảo sát dữ liệu');
  table(s,[['Câu hỏi cần trả lời','Cách kiểm tra'],['Dữ liệu có đủ và đọc được không?','Kiểm kê file, kiểm tra thời gian và giá trị tín hiệu'],['Té xuất hiện nhiều hay ít?','Đếm số lần té và tổng thời lượng có nhãn'],['Các nhóm nhãn có khác nhau không?','So sánh theo vị trí té, loại té và cờ chất lượng'],['Ba radar ghi nhận một lần té ra sao?','Xem ví dụ và so sánh từng radar'],['Có đặc điểm nào dễ gây hiểu nhầm?','Tìm tín hiệu lặp, vùng ghép và nguồn ghi dùng lại']],{widths:[535,617],h:390,size:25});
  text(s,'Kiểm kê và kiểm tra file dùng cả tập huấn luyện (train) lẫn tập kiểm tra mô hình (val). Phân tích sâu tín hiệu chỉ dùng train.',70,597,1130,75,25);

  s=old(4,'Quy mô dữ liệu và số lần té có nhãn');
  table(s,[['Nội dung','Train: để học','Val: để kiểm tra'],['Số chuỗi dữ liệu','13','5'],['Tổng thời lượng','6,18 giờ','2,05 giờ'],['Tổng số lần té có nhãn','359','119'],['Số nhãn dùng để chấm','186','67'],['Số nhãn bỏ qua khi chấm','173','52']],{widths:[590,281,281],h:350,size:26});
  text(s,'Chỉ một phần các lần té có nhãn tham gia tính điểm. Các lần còn lại vẫn nằm trong tín hiệu và cần được xử lý riêng.',70,551,1130,75,27,true);
  text(s,'478 nhãn té và 2.346 đoạn nguồn: chưa thấy mã trùng hoặc khoảng thời gian không hợp lệ.',70,637,1130,38,23);

  s=old(5,'Té chỉ chiếm khoảng 3% tổng thời gian');
  chartLabels(s,{names:['Té dùng để chấm','Té bỏ qua khi chấm'],axis:'Tỷ lệ trong tổng thời gian (%)',legendSize:21});
  side(s,'Phần lớn thời gian nằm ngoài nhãn té','Train: 97,05% thời gian ngoài nhãn té.\nVal: 96,65%.\n\nRiêng train chỉ có khoảng 6 phút té dùng để chấm trong 6,18 giờ dữ liệu.','Mô hình cần tìm những lần té ngắn giữa thời gian sinh hoạt dài.','Ngoài nhãn té chưa chắc hoàn toàn là sinh hoạt đã xác minh.');
  below(s,'Biểu đồ chỉ phóng phần 0-4%. Hai màu cộng lại là toàn bộ thời gian có nhãn té.');

  s=old(6,'Train có ít nhãn dùng để chấm ở vị trí 3');
  chartLabels(s,{names:['Dùng để chấm','Bỏ qua khi chấm'],axis:'Số lần té có nhãn trong train'});
  side(s,'Số lần té được ghi gần bằng nhau','Ba vị trí có 120, 119 và 120 lần té.\n\nSau khi xét cờ chất lượng, số nhãn dùng để chấm còn 89, 81 và 16.','Các nhãn dùng để chấm tập trung nhiều ở vị trí 1 và 2.','Vị trí 3 có 104/120 nhãn thuộc nhóm bỏ qua khi chấm.');
  below(s,'Đỏ: nhãn dùng để chấm. Vàng: nhãn bỏ qua. Chiều cao cả cột là tổng số lần té.');

  s=old(7,'Val chưa đo được tỷ lệ phát hiện té ở vị trí 3');
  chartLabels(s,{names:['Dùng để chấm','Bỏ qua khi chấm'],axis:'Số lần té có nhãn trong val'});
  side(s,'Vị trí 3 không có nhãn dùng để chấm','Val có 39 nhãn té ở vị trí 3, nhưng cả 39 đều thuộc nhóm bỏ qua.\n\n67 nhãn dùng để chấm chỉ đến từ vị trí 1 và 2.','Điểm val cao chưa cho biết mô hình tìm được bao nhiêu lần té ở vị trí 3.','Vẫn giữ nguyên dữ liệu val khi đánh giá.');
  below(s,'Khi báo cáo điểm mô hình, cần nêu rõ giới hạn này của tập kiểm tra.');

  s=old(8,'Số lần té giữa bốn loại khá đồng đều');
  chartLabels(s,{names:['Dùng để chấm','Bỏ qua khi chấm'],axis:'Số lần té có nhãn trong train'});
  side(s,'Mỗi loại có gần 90 lần té','Chute01-04 là bốn mã loại té.\n\nSố nhãn dùng để chấm theo loại lần lượt là 42, 52, 51 và 41.','Chênh lệch giữa các loại té nhỏ hơn nhiều so với chênh lệch thời gian té và sinh hoạt.','Biểu đồ đếm số lần té, không đo thời lượng.');
  below(s,'Ưu tiên đầu tiên là giúp mô hình học được các lần té hiếm giữa thời gian không té dài.');

  s=old(9,'Phần chuyển động té thường kéo dài khoảng 2 giây');
  chartLabels(s,{names:['Dùng để chấm','Bỏ qua khi chấm'],axis:'Thời lượng nhãn ở giữa phân bố (giây)',legendSize:21});
  side(s,'Mỗi lần té dài ngắn khác nhau','Với nhãn dùng để chấm trong train, giá trị ở giữa phân bố là 1,82 giây.\n\nKhoảng 80% nhãn dài từ 1,18 đến 2,92 giây. Dài nhất là 5 giây.','Mô hình cần tìm cả lúc bắt đầu và kết thúc, thay vì luôn báo một đoạn dài cố định.','Thời lượng này không gồm thời gian nằm trên sàn sau té.');
  below(s,'Giá trị ở giữa phân bố gọi là trung vị: một nửa nhãn ngắn hơn, một nửa dài hơn mốc đó.');

  s=old(10,'Các file đọc được và có mốc thời gian nhất quán');
  table(s,[['Nội dung đã kiểm tra','Kết quả'],['Đọc toàn bộ tín hiệu của 18 chuỗi','Đọc đủ, đúng cấu trúc'],['Giá trị số bị thiếu hoặc vô hạn (NaN, Inf)','Không phát hiện'],['Khung tín hiệu có toàn số 0','Không phát hiện'],['Thời gian lùi hoặc sai bước 0,02 giây','Không phát hiện'],['Sai số so với lưới thời gian đều','Khoảng 2,27 × 10⁻¹³ giây']],{widths:[800,352],h:355,size:25});
  text(s,'Chưa thấy lỗi file cản trở bước xử lý tín hiệu và huấn luyện.',70,557,1130,46,28,true);
  text(s,'Các kiểm tra này chưa xác nhận mọi nhãn đều chính xác. Chúng cũng chưa giải thích được các đoạn tín hiệu lặp ở phần sau.',70,619,1130,65,25);

  s=old(11,'Một lần té có thể hiện rõ ở radar này, ít rõ ở radar khác');
  chartLabels(s,{names:['Mức tín hiệu sau lọc nền'],axis:'Mức tín hiệu sau lọc nền (×10⁻⁴)'});
  side(s,'Ví dụ một lần té ở vị trí 1','Ta trừ phần nền ước lượng từ các khung hình trước rồi đo độ lớn phần tín hiệu còn lại.\n\nTrong ví dụ này, radar 29444 có giá trị lớn nhất.','Giữ riêng ba radar giúp tránh bỏ sót góc quan sát có tín hiệu rõ.','Một ví dụ chưa đủ để chọn cách kết hợp radar tốt nhất.');
  below(s,'Cột cao hơn nghĩa là tín hiệu sau lọc nền lớn hơn trong nhãn té. Đây chưa phải độ chính xác.');

  s=add('measure','Cách đo mức tín hiệu thay đổi theo thời gian');
  text(s,'Để so sánh nhiều đoạn dữ liệu, ta cần một chỉ số giống nhau cho mọi đoạn.',70,164,1130,42,28,true);
  table(s,[['Cách tính','Cách hiểu'],['1. So sánh hai khung hình liên tiếp','Hai khung cách nhau 0,02 giây'],['2. Gộp chênh lệch ở 368 giá trị bằng RMS','RMS là cách gộp độ lớn thành một con số'],['3. Trong mỗi đoạn 2 giây, lấy mốc 95% (P95)','95% mức chênh lệch không vượt quá mốc này'],['4. So sánh các đoạn bằng giá trị trung vị','Một nửa số đoạn nằm dưới, một nửa nằm trên']],{y:227,h:300,widths:[595,557],size:25});
  text(s,'Các trang tiếp theo gọi đại lượng này là “chỉ số biến động”. Chỉ số cao nghĩa là có những thời điểm tín hiệu thay đổi nhiều trong đoạn đang xét.',70,554,1130,78,27,true);
  text(s,'Chỉ số này khác độ lớn tín hiệu sau lọc nền ở ví dụ trước. Cả hai đều chưa phải điểm dự đoán té.',70,640,1130,34,23);
  note(s,'Chỉ số biến động là delta_rms_p95. Tại từng thời điểm lấy RMS của sai phân giữa hai frame CIR kế tiếp trên 368 bin, rồi lấy phân vị 95% trong cửa sổ. Các biểu đồ tổng hợp dùng trung vị giữa các cửa sổ. Các cửa sổ dài 2 giây chỉ là cách lấy mẫu cho EDA, chưa phải lựa chọn độ dài đầu vào mô hình.', [ROOT+'/cell07_colab_output.txt','C:/workspace/project/ABC2027/ABC2027_EDA.ipynb']);

  s=old(12,'Radar có chỉ số biến động lớn nhất thay đổi theo vị trí té');
  chartLabels(s,{axis:'Chỉ số biến động, trung vị (×10⁻⁴)'});
  side(s,'Mỗi vị trí nổi bật ở một radar','Trong các nhãn dùng để chấm:\nVị trí 1: radar 29444 cao nhất.\nVị trí 2: radar 30722 cao nhất.\nVị trí 3: radar 29171 cao nhất.','Có lý do để giữ đủ ba radar và thử các cách kết hợp chúng.','Giá trị lớn hơn chưa bảo đảm mô hình nhận biết té tốt hơn.');
  below(s,'Mỗi cột tóm tắt một nhóm lần té. Vị trí 3 chỉ có 16 nhãn dùng để chấm trong train.');

  s=old(13,'Sinh hoạt cũng có thể làm tín hiệu biến động lớn');
  chartLabels(s,{names:['Té dùng chấm','Sinh hoạt xa nối','Sinh hoạt gần nối'],axis:'Chỉ số biến động, trung vị (×10⁻⁵)',legendSize:20});
  side(s,'Ba nhóm đoạn 2 giây trong train','Đỏ: 186 đoạn giữa nhãn té.\nXanh: 5.224 đoạn sinh hoạt xa chỗ ghép.\nTím: 1.416 đoạn sinh hoạt gần chỗ ghép.\n\nỞ radar 29171, cột tím cao hơn cột đỏ.','Mức biến động lớn có thể xuất hiện ở cả đoạn té lẫn đoạn sinh hoạt.','“Gần nối” chỉ vị trí của đoạn dữ liệu so với chỗ ghép.');
  below(s,'Ta dùng cùng một chỉ số cho cả ba nhóm. Chưa có mô hình phát hiện té trong phép so sánh này.');

  s=add('ecdf','Cách đọc các đường phân bố ở hai trang tiếp theo');
  table(s,[['Trên hình','Cách đọc'],['Trục ngang: chỉ số biến động','Càng sang phải, tín hiệu thay đổi càng nhiều'],['Trục dọc: tỷ lệ số đoạn','0,5 nghĩa là 50% số đoạn có giá trị không vượt mốc trên trục ngang'],['Tìm giá trị ở giữa một nhóm','Nhìn tại độ cao 0,5, tìm chỗ đường màu đi qua rồi đọc trục ngang'],['Các đường màu nằm gần hoặc cắt nhau','Nhiều đoạn thuộc các nhóm khác nhau có chỉ số tương tự nhau']],{y:167,h:300,widths:[440,712],size:26});
  text(s,'Chú giải màu: đỏ là té dùng để chấm, vàng là té bỏ qua khi chấm. Xanh là sinh hoạt xa chỗ ghép, tím là sinh hoạt gần chỗ ghép. Xám là nhóm sinh hoạt trong vùng đệm của cách lấy mẫu.',70,495,1130,113,26);
  text(s,'Đường lệch sang phải cho thấy chỉ số có xu hướng lớn hơn. Trục ngang dùng thang phi tuyến nên các khoảng cách không biểu diễn mức tăng đều.',70,621,1130,60,24,true);
  note(s,'ECDF là hàm phân phối tích lũy thực nghiệm. Trục x của hình gốc dùng symlog. Giá trị n trong chú giải là số cửa sổ. Các đường không phải đường ROC và không trực tiếp cho biết F1 hay tỷ lệ báo nhầm. Mô tả nhóm vùng đệm theo cách phân nhóm của notebook, không diễn giải đó là vùng có nhãn té.', [ROOT+'/cell07_window_distributions_original.png',ROOT+'/cell07_colab_output.txt']);

  s=old(14,'Radar 29444: nhóm té thường có chỉ số biến động cao hơn');
  side(s,'So sánh đường đỏ với đường xanh','Đường đỏ thường nằm về bên phải đường xanh.\n\nTại mốc 50% số đoạn, chỉ số của nhóm té cao gấp 3,22 lần nhóm sinh hoạt xa chỗ ghép.','Hai nhóm vẫn có nhiều giá trị giống nhau. Một ngưỡng đơn lẻ chưa tách rõ được té và sinh hoạt.','Kết quả chỉ mô tả các đoạn train đã chọn.');

  s=old(15,'Radar 29171: sinh hoạt gần chỗ ghép cũng biến động lớn');
  side(s,'So sánh đường tím với đường đỏ','Tại mốc 50% số đoạn, chỉ số của nhóm sinh hoạt gần chỗ ghép cao gấp 2,25 lần nhóm té.\n\nĐây là so sánh chỉ số biến động, không phải độ mạnh của cú té.','Nếu chỉ dựa vào biến động lớn để báo té, mô hình có thể báo nhầm ở đoạn sinh hoạt.','Cần chạy mô hình mới biết có báo nhầm và bao nhiêu lần.');

  s=old(16,'Nhiều cặp khung hình liên tiếp có tín hiệu giống hệt nhau');
  chartLabels(s,{categories:['29171','29444','30722','Cả ba'],axis:'Tỷ lệ cặp khung hình giống nhau (%)'});
  side(s,'Ví dụ cách đếm một cặp lặp','Nếu tín hiệu lúc 1,00 giây giống hệt lúc 1,02 giây, ta đếm một cặp lặp.\n\nTrên từng radar, khoảng 26,3% cặp trong train thuộc trường hợp này.','Cần giữ đúng mốc thời gian khi xử lý, kể cả ở những khung có giá trị lặp.','Chưa biết nguyên nhân. Chưa đủ cơ sở kết luận mất gói dữ liệu.');
  below(s,'“Cả ba” nghĩa là từng radar đều giữ nguyên so với chính nó ở cùng cặp thời điểm.');

  s=old(17,'Ví dụ một đoạn tín hiệu giữ nguyên ở cả ba radar');
  text(s,'Tín hiệu radar 29171 trước xử lý',64,158,550,35,25,true);
  text(s,'Chênh lệch giữa hai khung hình liên tiếp',660,158,556,35,25,true);
  text(s,'Vùng tím gồm 62 khung hình liên tiếp có giá trị giữ nguyên.',70,493,1130,45,29,true);
  text(s,'Vùng này phủ 1,24 giây trong một đoạn pha trà. Hình trái cho thấy các dải tín hiệu không đổi. Hình phải gần trắng vì chênh lệch bằng 0 trong phần giữ nguyên.',70,551,1130,85,26);
  text(s,'Kiểm tra số xác nhận hiện tượng ở cả ba radar. Hình chỉ minh họa một radar. Nguyên nhân vẫn chưa rõ.',70,643,1130,36,23);

  s=old(18,'Tín hiệu quanh chỗ ghép biến động hơn đoạn lân cận');
  chartLabels(s,{names:['Gần chỗ ghép / lân cận'],axis:'Tỷ số chỉ số biến động (lần)'});
  side(s,'So sánh quanh cùng một chỗ ghép','Với mỗi chỗ ghép, lấy chỉ số gần đó chia cho chỉ số của đoạn lân cận đủ điều kiện so sánh.\n\nGiá trị ở giữa các tỷ số của radar 29171 là 4,32 lần.','Nên kiểm tra riêng các vùng này khi tìm nguyên nhân mô hình báo nhầm.','Chưa tách được ảnh hưởng của hoạt động và việc ghép đoạn.');
  below(s,'Tỷ số 1 nghĩa là hai vùng ngang nhau. Mỗi radar có 1.645 phép so sánh hợp lệ trong train.');

  s=old(19,'Ví dụ vùng chuyển từ đoạn đọc sách sang đoạn đánh răng');
  text(s,'Trục ngang là thời gian so với đầu chỗ ghép.\nNền cam: vùng gần ghép. Nền xanh nhạt: vùng lân cận để so sánh.\nCác vệt đỏ/xanh thể hiện mức tín hiệu thay đổi.',75,550,720,115,24);
  side(s,'Không có nhãn té trong đoạn này','Hình cho thấy chênh lệch tín hiệu của radar 29171.\n\nChỉ số gần chỗ ghép cao gấp 6,65 lần vùng lân cận trong ví dụ đã chọn.','Biến động rõ vẫn xuất hiện ở đoạn sinh hoạt. Vì vậy, chỉ nhìn biến động chưa đủ để nhận biết té.','Ví dụ chọn từ nhóm tỷ số cao, không đại diện mọi chỗ ghép.');

  s=old(20,'Các đoạn té có tỷ lệ khung hình lặp thấp hơn ở trung vị');
  chartLabels(s,{categories:['Sinh hoạt\nxa nối','Sinh hoạt\ngần nối','Té dùng\nđể chấm','Té bỏ qua\nkhi chấm'],axis:'Trung vị tỷ lệ cặp lặp trong đoạn 2 giây (%)'});
  side(s,'So sánh các đoạn cùng dài 2 giây','Mỗi đoạn có 100 khung hình và 99 cặp liên tiếp.\n\nGiá trị trung vị: sinh hoạt xa nối 28,28%, té dùng để chấm 18,18%.','Cần kiểm tra mô hình có học nhận biết chuyển động té hay chỉ dựa vào khác biệt về tín hiệu lặp.','Chưa biết nguyên nhân chênh lệch hoặc khả năng dùng nó để dự đoán.');
  below(s,'Ba radar cho cùng các trung vị sau làm tròn. Tỷ lệ của từng đoạn vẫn có thể khác nhiều.');

  s=old(21,'Hai nhóm nhãn còn khác nhau về vị trí và thời lượng');
  table(s,[['Đặc điểm trong train','Dùng để chấm','Bỏ qua khi chấm'],['Số lần té có nhãn','186','173'],['Tỷ lệ nhãn thuộc vị trí 3 trong mỗi nhóm','8,6%','60,1%'],['Phần đoạn 2 giây nằm trong nhãn té, trung vị','91%','73%']],{widths:[650,251,251],h:275,size:25});
  text(s,'Nhóm bỏ qua có nhiều nhãn ở vị trí 3 hơn. Các đoạn 2 giây của nhóm này cũng thường chứa ít thời gian thuộc nhãn té hơn.',70,479,1130,90,27,true);
  text(s,'Vì vị trí và phần thời gian té cùng khác nhau, ta chưa thể quy mọi khác biệt tín hiệu cho chất lượng nhãn.',70,589,1130,70,26);

  s=old(22,'Các lần té xuất hiện ở đâu trong năm chuỗi val?');
  chartLabels(s,{axis:'Phút tính từ đầu từng chuỗi dữ liệu'});
  text(s,'Mỗi hàng là một chuỗi. Đỏ: té dùng để chấm. Vàng: té bỏ qua. Xám: ngoài nhãn té.',75,586,1120,55,23);
  text(s,'Val_04 dài 5,19 phút. Phần trắng sau thanh là lúc file đã kết thúc, không có dữ liệu để đánh giá.',70,642,1130,40,24,true);

  s=old(23,'Các lần té rất ngắn so với chiều dài chuỗi train');
  chartLabels(s,{axis:'Phút tính từ đầu từng chuỗi dữ liệu'});
  text(s,'Mỗi hàng là một chuỗi. Đỏ: té dùng để chấm. Vàng: té bỏ qua. Xám: ngoài nhãn té.',75,586,1120,55,23);
  text(s,'Các vạch té mỏng vì nhãn chỉ dài vài giây. Đánh giá trên toàn chuỗi mới thấy được các lần báo nhầm ngoài nhãn té.',70,642,1130,45,24,true);

  s=old(24,'Nhiều đoạn 2 giây có thể cùng đến từ một file ghi gốc');
  table(s,[['File ghi gốc của hoạt động sinh hoạt','Số đoạn 2 giây lấy ra'],['Faire_pates_5.json','240'],['Faire_pates_4.json','198'],['Faire_pates_12.json','188'],['Faire_pates_9.json','187'],['Faire_pates_6.json','178']],{widths:[800,352],h:310,size:26});
  text(s,'5.224 đoạn sinh hoạt xa chỗ ghép được lấy từ 90 file ghi gốc. Vì vậy, số đoạn lớn chưa có nghĩa là có nhiều lần ghi độc lập.',70,515,1130,80,27,true);
  text(s,'Muốn biết train và val có dùng lại đúng cùng tín hiệu hay không, cần đối chiếu cả file gốc lẫn khoảng thời gian trích ra. Chỉ trùng tên file chưa đủ để kết luận.',70,615,1130,65,25);

  s=old(25,'Những điều EDA hiện tại chưa thể trả lời');
  table(s,[['Điều đã biết về dữ liệu','Điều cần kiểm chứng thêm'],['Té được diễn lại trên thảm, chuỗi dài do ghép','Mô hình có làm tốt với tình huống ngoài đời không?'],['Một file gốc có thể đóng góp nhiều đoạn','Train và val có dùng trùng khoảng tín hiệu nào không?'],['Val không có nhãn chấm ở vị trí 3','Mô hình phát hiện được bao nhiêu lần té tại vị trí này?'],['Tài liệu nêu sai số biên nhãn khoảng 0,5-1 giây','Mốc bắt đầu và kết thúc thực tế chính xác đến đâu?'],['Chưa huấn luyện mô hình','Điểm phát hiện và số lần báo nhầm đạt mức nào?']],{widths:[580,572],h:385,size:25});
  text(s,'EDA cho biết đặc điểm và giới hạn của dữ liệu. Kết quả mô hình cần một giai đoạn thí nghiệm riêng.',70,597,1130,70,27,true);

  s=add('metric','Challenge chấm một lần phát hiện té như thế nào?');
  text(s,'Mô hình cần trả về thời điểm bắt đầu và kết thúc. Bộ chấm so đoạn dự đoán với đoạn nhãn của cùng một lần té.',70,166,1130,72,27);
  table(s,[['Khái niệm','Cách hiểu'],['Độ trùng theo thời gian (tIoU)','Thời gian hai đoạn giao nhau chia cho thời gian hợp của chúng'],['Té tìm đúng, té bỏ sót và báo nhầm','Bộ chấm ghép từng dự đoán với tối đa một nhãn té'],['F1 theo sự kiện','Điểm tổng hợp việc tìm đủ lần té và hạn chế báo nhầm'],['Điểm xếp hạng chính','Trung bình F1 tại ba mức tIoU: 0,1; 0,3; 0,5']],{y:265,h:285,widths:[435,717],size:25});
  text(s,'Ví dụ: nhãn từ giây 10 đến 12, dự đoán từ 10 đến 14. Phần giao dài 2 giây, phần hợp dài 4 giây, nên tIoU = 0,5.',70,579,1130,70,26,true);
  text(s,'tIoU càng cao thì yêu cầu khớp thời gian càng chặt. Đánh giá phải dùng đầy đủ chuỗi val và đúng quy tắc bỏ qua nhãn.',70,651,1130,32,22);
  note(s,'Theo README và evaluator công bố: ghép tham lam theo score giảm dần, một-một. Điểm xếp hạng là mean event F1 tại tIoU 0.1, 0.3, 0.5. Khi bằng điểm, ưu tiên trung vị sai số tuyệt đối mốc bắt đầu nhỏ hơn tại 0.3, sau đó số báo động giả mỗi giờ ít hơn tại 0.3. Quy tắc ignored và --ignore-flagged theo tài liệu. Chưa có điểm mô hình của nhóm trong báo cáo.', ['C:/workspace/project/ABC2027/data/README.md','C:/workspace/project/ABC2027/data/src/abc2027/evaluate.py']);

  s=old(26,'Từ kết quả khảo sát đến bước xây mô hình');
  table(s,[['Điều rút ra từ EDA','Bước thử nghiệm tiếp theo'],['Thời gian té ít hơn nhiều thời gian ngoài nhãn','Tăng cơ hội thấy ví dụ té khi lấy mẫu huấn luyện'],['Một radar chưa quan sát rõ mọi vị trí','Dùng đủ ba radar và so sánh các cách kết hợp'],['Sinh hoạt và vùng ghép cũng có biến động lớn','Cho mô hình học cả những đoạn không té có chuyển động'],['Nhãn bỏ qua vẫn có thể chứa té','Loại chúng khỏi phần tính lỗi phù hợp khi huấn luyện']],{widths:[570,582],h:310,size:25});
  text(s,'Trước tiên cần kiểm tra việc dùng lại nguồn giữa train và val, sau đó chạy một mô hình đơn giản làm mốc so sánh.',70,516,1130,80,28,true);
  text(s,'Khi đánh giá, giữ nguyên toàn bộ val. Xem cả số lần té tìm đúng, lần té bỏ sót và những vị trí mô hình báo nhầm.',70,614,1130,65,26);

  s=old(27,'Ví dụ bổ sung: đỉnh tín hiệu lớn nhất nằm ngoài nhãn té');
  chartLabels(s,{names:['Lớn nhất trong đoạn xem','Lớn nhất trong nhãn té'],axis:'Mức tín hiệu sau lọc nền (×10⁻⁴)',legendSize:20});
  side(s,'Một ví dụ có nhãn bỏ qua khi chấm','Dùng cùng cách lọc nền như ví dụ ba radar trước đó.\n\nVới radar 30722, đỉnh của toàn đoạn xem cao gấp 20,5 lần đỉnh trong nhãn té.','Trong đoạn chứa té, vẫn có thể có tín hiệu lớn hơn ở trước hoặc sau khoảng nhãn.','Một ví dụ chưa đủ để khẳng định nhãn đặt sai.');
  below(s,'“Toàn đoạn xem” bao gồm cả nhãn té. Hai cột đo trên các khoảng có phần thời gian chung.');

  s=old(28,'Ví dụ bổ sung: đi bộ cũng tạo tín hiệu lớn sau lọc nền');
  chartLabels(s,{names:['Lớn nhất khi đi bộ'],axis:'Mức tín hiệu sau lọc nền (×10⁻⁴)'});
  side(s,'Đây là một đoạn đi bộ trong train','Ta trừ nền rồi đo phần tín hiệu còn lại, như ví dụ trước.\n\nRadar 29444 có đỉnh lớn nhất trong ba radar ở đoạn đi bộ này.','Ví dụ không té để huấn luyện cần có cả hoạt động chuyển động, thay vì chỉ có người đứng yên.','Một đoạn đi bộ chưa đại diện mọi hoạt động sinh hoạt.');
  below(s,'Biểu đồ minh họa rằng tín hiệu lớn vẫn có thể xuất hiện trong hoạt động sinh hoạt.');

  s=old(29,'Ví dụ bổ sung: tín hiệu đã thay đổi trước chỗ ghép');
  text(s,'Trục ngang là thời gian so với đầu chỗ ghép đang xét.\nCác vệt đỏ/xanh cho thấy tín hiệu thay đổi trước cả mốc 0 giây.',75,550,720,100,25);
  side(s,'Có hai chỗ ghép gần nhau trong ví dụ','Hình thể hiện chênh lệch giữa hai khung hình của radar 30722.\n\nChỉ số gần chỗ ghép đang xét cao gấp 4,99 lần đoạn lân cận đủ điều kiện so sánh.','Cần xem diễn biến xung quanh. Chưa thể coi mọi biến động gần chỗ ghép là do thao tác ghép gây ra.','Ví dụ chọn có chủ đích để xem kỹ, không đại diện toàn bộ dữ liệu.');

  const order=[];
  for(let i=0;i<original.length;i++) {
    order.push(original[i].id);
    if(i===1)order.push(added.get('labels').id);
    if(i===10)order.push(added.get('measure').id);
    if(i===12)order.push(added.get('ecdf').id);
    if(i===24)order.push(added.get('metric').id);
  }
  presentation.slides.reorder(order.map(id=>'sl/'+id));
  presentation.slides.items.forEach((sl,i)=>{
    sl.shapes.items[1].text=`${i+1}. ${titleById.get(sl.id)}`;
    sl.shapes.items[4].text=String(i+1);
    if(notesById.has(sl.id))sl.speakerNotes.text=notesById.get(sl.id);
    copy.push({page:i+1,title:titleById.get(sl.id),text:sl.shapes.items.map(q=>q.text.toString()).filter(Boolean)});
  });
  await fs.writeFile('C:/workspace/project/ABC2027/reports/eda/slides_build/revised_copy_v4.json',JSON.stringify(copy,null,2));
  return {pages:presentation.slides.items.length,allPagesRewritten:true,addedExplanations:added.size};
}
