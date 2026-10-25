export async function build(presentation, fs) {
  const ROOT = 'C:/workspace/project/ABC2027/reports/eda/2026-10-21';
  const FONT = 'Times New Roman';
  presentation.slides.keep([]);
  presentation.theme.defaultFont = FONT;
  const slides = [];
  const txt = (s, text, x, y, w, h, size=24, bold=false, align='left', color='#111111') => {
    const sh=s.shapes.add({geometry:'textbox',name:text.slice(0,65),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    sh.text=text;
    sh.text.style={typeface:FONT,fontSize:size,bold,color,alignment:align,verticalAlignment:'top',autoFit:'none',insets:0,wrap:'square'};
    return sh;
  };
  const rule=(s,y)=>s.shapes.add({geometry:'line',position:{left:64,top:y,width:1152,height:0},line:{fill:'#777777',width:1}});
  function page(title, source='', note='', appendix=false) {
    const s=presentation.slides.add(); s.background.fill='#FFFFFF'; slides.push(s);
    txt(s,'KHẢO SÁT DỮ LIỆU UWB CHO PHÁT HIỆN TÉ NGÃ',64,28,1152,32,23,true,'center');
    txt(s,title,64,82,1152,40,30,true); rule(s,130);
    txt(s,appendix?'Phụ lục hình kiểm chứng':'ABC2027 · EDA ngày 21/10/2026',64,688,1080,20,15,false,'left','#555555');
    txt(s,String(slides.length),1165,686,50,22,16,false,'right','#555555');
    s.speakerNotes.text=(note||'')+'\n\nNguồn: '+source;
    return s;
  }
  function table(s, values, x, y, w, h, widths, size=23) {
    const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
    t.styleOptions={headerRow:false,bandedRows:false};
    t.borders.assign({fill:'#888888',width:0.7,style:'solid'});
    for(let r=0;r<values.length;r++) for(let c=0;c<values[0].length;c++) {
      const cell=t.getCell(r,c);cell.fill=r===0?'#EEEEEE':'#FFFFFF';
      cell.text.style={typeface:FONT,fontSize:size,bold:r===0,color:'#111111',alignment:c===0?'left':'center',verticalAlignment:'middle',insets:{left:12,right:12,top:7,bottom:7}};
    }
    return t;
  }
  async function img(s,f,x,y,w,h,alt='') {
    const b=await fs.readFile(ROOT+'/'+f);
    s.images.add({dataUrl:'data:image/png;base64,'+b.toString('base64'),contentType:'image/png',alt:alt||f,fit:'contain',position:{left:x,top:y,width:w,height:h}});
  }
  function para(s,heading,body,x,y,w,size=24) {
    txt(s,heading,x,y,w,38,size,true);
    txt(s,body,x,y+43,w,110,size,false);
  }
  const source=(...names)=>names.map(n=>ROOT+'/'+n).join('\n');
  let s;

  s=page('1. Mục tiêu khảo sát',source('cell01_colab_output.txt','cell08_analysis.md'),
    'Mở đầu: chúng ta muốn biết dữ liệu có đủ tin cậy để bắt đầu mô hình hay chưa, và điều gì có thể làm điểm validation trở nên dễ hiểu nhầm. Báo cáo gồm 17 trang chính và 5 trang phụ lục. Kết quả là EDA, chưa có mô hình huấn luyện hay điểm phát hiện của nhóm.');
  txt(s,'EDA DỮ LIỆU ABC2027',80,215,1120,64,40,true,'center');
  txt(s,'Quá trình EDA và những điều cần lưu ý trước baseline',130,303,1020,60,29,false,'center');
  txt(s,'Bài toán: tìm thời điểm bắt đầu và kết thúc từng lần té trong stream.',100,365,1080,40,25,false,'center');
  txt(s,'18 stream · 3 radar · 478 nhãn té ngã',180,426,920,45,27,false,'center');
  txt(s,'Ưu tiên: điểm challenge. Sau đó mới mở rộng thành nghiên cứu.',180,491,920,60,25,false,'center');
  txt(s,'Phạm vi: dữ liệu train và val đã cung cấp, chưa huấn luyện',180,595,920,35,21,false,'center','#555555');

  s=page('2. Cấu trúc dữ liệu', 'C:/workspace/project/ABC2027/data/README.md\n'+source('cell02_colab_output.txt','cell03_analysis.md'),
    'Một event là một lần té, ba radar cùng quan sát event đó. Dataset 1/2/3 là các nhóm vị trí té trong cùng căn hộ. Chute01–04 là loại té. Các khái niệm này độc lập với số radar. CIR ở đây là đáp ứng xung kênh dưới dạng số đã cung cấp, không tự quy đổi 368 bin thành mét. T chỉ số frame. Một giây có 50 frame đồng bộ. Streams là chuỗi ghép từ đoạn nguồn, có crossfade 0,2 giây. Composition chỉ dùng audit, không đưa làm đầu vào suy luận.');
  table(s,[['Thành phần','Hiểu đơn giản'],['Một stream','Một chuỗi dài có sinh hoạt thường ngày và té ngã'],['3 radar: 29171, 29444, 30722','Ba góc quan sát đồng thời của cùng diễn biến'],['Dataset 1, 2, 3','Ba vị trí ghi té trong căn hộ'],['Chute01, 02, 03, 04','Bốn loại té'],['CIR: (3, T, 368), 50 Hz','Mỗi frame có 368 giá trị ở mỗi radar']],64,160,1152,350,[400,752],25);
  txt(s,'Một lần té vẫn là một event, dù cả ba radar đều ghi lại.',70,548,1130,42,28,true);
  txt(s,'Stream ghép nhiều đoạn nguồn, có chuyển tiếp khoảng 0,20 giây.',70,610,1130,40,24);

  s=page('3. Quá trình EDA',source('README.md','cell02_analysis.md','cell04_analysis.md','cell05_analysis.md','cell06_analysis.md','cell07_analysis.md','cell08_analysis.md'),
    'Cell 1 xác minh runtime và đúng thư mục dữ liệu trên Drive. Cell 2 đọc metadata và nhãn. Cell 3 xem ví dụ tín hiệu train. Cell 4 quét kỹ thuật toàn bộ train/val. Các phân tích tín hiệu sâu ở Cell 5–7 chỉ dùng train. Cell 8 tổng hợp mất cân bằng nhãn cả hai split. Ta không thử kiến trúc hay chọn threshold mô hình ở đây.');
  table(s,[['Cell','Câu hỏi','Cách kiểm tra'],['1–2','Có đủ dữ liệu và nhãn hợp lệ?','Kiểm kê file, đối chiếu event và segment'],['3','Một lần té trông như thế nào?','Xem CIR và tín hiệu biến thiên của từng radar'],['4','File có lỗi số học hoặc thời gian?','Quét đủ 18 stream theo chunk'],['5–6','Frame lặp và điểm nối có gì lạ?','Thống kê rồi xem lại ví dụ cụ thể trên train'],['7','Té khác sinh hoạt ở đâu?','So sánh cửa sổ 2 giây và phân tầng vị trí'],['8','Mất cân bằng nằm ở chỗ nào?','Đo thời lượng, số event và timeline']],64,163,1152,434,[105,410,637],24);
  txt(s,'Ta kiểm tra dữ liệu trước, rồi mới chọn cách học từ dữ liệu.',70,626,1120,34,25,true);

  s=page('4. Quy mô và nhãn',source('cell02_colab_output.txt','cell08_colab_output.txt'),
    'Thời lượng dùng T/50 theo evaluator. 13 train có 1.112.735 frame, 5 val có 368.790 frame. Tổng khoảng 8,23 giờ. Evaluable là nhóm nhãn được dùng để chấm khi bật ignore-flagged. Ignored là hợp các cờ theo evaluator, không phải tập không té. 478 event và 2.346 dòng composition không có ID trùng hay khoảng/stream không hợp lệ trong kiểm tra metadata. Chưa có test ở bộ dữ liệu local. Số segment không phải số người.');
  table(s,[['Chỉ số','Train','Val'],['Số stream','13','5'],['Thời lượng','6,18 giờ','2,05 giờ'],['Số frame đồng bộ','1.112.735','368.790'],['Tất cả nhãn té','359','119'],['Nhãn dùng để chấm (evaluable)','186','67'],['Nhãn bỏ qua khi chấm (ignored)','173','52']],64,160,1152,380,[630,261,261],25);
  txt(s,'478 event và 2.346 đoạn nguồn: không thấy ID trùng hay khoảng thời gian sai.',70,573,1130,62,24);
  txt(s,'Té evaluable thường ngắn: trung vị 1,82 giây ở train và 2,00 giây ở val.',70,634,1130,35,23);

  s=page('5. Nhãn bị lệch rõ ở vị trí 3',source('cell02_colab_output.txt','cell08_colab_output.txt'),
    'Bảng giữ cả evaluable và ignored để thấy tổng số lần té ở ba vị trí vẫn gần cân bằng. Dataset 3 có 104/120 nhãn ignored ở train và 39/39 ở val. Các cờ low quality và needs_review có thể cùng xuất hiện, phải lấy hợp chứ không cộng. Val không có evaluable ở vị trí 3 nên không đủ để đánh giá khả năng tổng quát theo vị trí này. Điều này không cho phép loại vị trí 3 khỏi mô hình hay coi ignored là background.');
  table(s,[['Vị trí','Train: chấm','Train: bỏ qua','Val: chấm','Val: bỏ qua'],['Dataset 1','89','31','33','7'],['Dataset 2','81','38','34','6'],['Dataset 3','16','104','0','39']],64,166,1152,250,[280,218,218,218,218],26);
  para(s,'Tổng số lần té vẫn gần cân bằng','Train có 120 / 119 / 120 event theo ba vị trí.',70,460,1100,26);
  txt(s,'Val không có event evaluable ở vị trí 3. Đây là một khoảng trống đánh giá.',70,591,1110,65,27,true);

  s=page('6. Một ví dụ té ngã trên ba radar',source('cell03_colab_output.txt','cell03_01_train_01_0055.png'),
    'Ví dụ train_01_0055, Dataset 1, Chute03, evaluable. GT 631,22 đến 632,78 giây. Đây là ví dụ có chủ đích, không đại diện toàn tập. Hình gốc từ Colab. Các panel thể hiện cùng một cửa sổ qua ba radar. Raw CIR chứa nền tĩnh, nên cần xem cùng biểu diễn loại nền/biến thiên mà cell đã dùng. Trong nhãn fall, RMS của radar 29444 lớn hơn hai radar còn lại. Không gọi đây là SNR, không coi nó là accuracy.');
  await img(s,'cell03_01_train_01_0055.png',64,150,905,520,'Ví dụ té Dataset 1 trên cả ba radar');
  para(s,'Cùng một lần té','Ba radar có mức phản ứng khác nhau.',992,182,220,24);
  para(s,'Vùng nhãn','Khoảng té chỉ kéo dài 1,56 giây.',992,352,220,24);
  txt(s,'Ví dụ giúp đọc tín hiệu. Kết luận toàn tập cần thống kê.',992,526,220,123,23,false);

  s=page('7. Kiểm tra kỹ thuật trên toàn bộ dữ liệu',source('cell04_colab_output.txt','cell04_plot_original.png'),
    'Cell 4 đọc đủ CIR của toàn bộ 18 stream theo chunk. Không thấy NaN/Inf, frame toàn 0 hay timestamp không tăng/sai bước/lệch lưới theo các tiêu chí đã chạy. Sai số lưới lớn nhất khoảng 2,27e-13 giây, ở mức số học. Kết quả này chỉ xác nhận các kiểm tra kỹ thuật, không chứng minh nhãn đúng hay quá trình thu hoàn hảo. Hình gốc có repeat pairs khoảng 24–28% theo stream/radar, từ đây mới đi sâu Cell 5.');
  table(s,[['Kiểm tra','Kết quả'],['Schema và đọc đủ frame','18/18 stream đạt'],['NaN / Inf, frame toàn 0','Không phát hiện'],['Timestamp: 50 Hz, tăng đều','Không phát hiện bước thời gian sai']],64,157,1152,196,[780,372],24);
  await img(s,'cell04_plot_original.png',64,372,1152,264,'Tổng hợp kỹ thuật và repeat pairs trên toàn bộ stream');
  txt(s,'Điểm cần xem tiếp: khoảng một phần tư cặp frame liền nhau giống hệt.',70,645,1140,32,23,true);

  s=page('8. Frame lặp xuất hiện thường xuyên',source('cell05_colab_output.txt'),
    'Tỷ lệ tính trên tổng cặp frame liền nhau của 13 train, có giữ frame trước qua ranh giới chunk. ALL_3 nghĩa là mỗi radar giữ nguyên so với chính nó tại cùng cặp thời điểm, không phải ba radar có cùng giá trị. Khoảng 99% run lặp có 2 frame, khác mẫu số với repeat_pair_pct. Run 2 frame cách nhau 0,02 giây. Max ALL_3 là 62 frame, span từ frame đầu đến cuối 1,22 giây, khoảng phủ [start,end) 1,24 giây. 109 run dài ít nhất 0,5 giây không tương ứng 109 lỗi gốc độc lập vì nguồn có thể lặp lại.');
  table(s,[['Radar','Cặp frame giống hệt','Span lặp dài nhất'],['29171','26,33%','1,36 giây'],['29444','26,34%','1,48 giây'],['30722','26,22%','1,48 giây'],['Cả ba cùng giữ nguyên','23,62%','1,22 giây']],64,162,1152,300,[480,336,336],26);
  para(s,'Phần lớn chỉ lặp hai frame','Khoảng 99% run lặp có đúng hai frame.',70,505,1100,26);
  txt(s,'Ta giữ nguyên trục thời gian. Chưa có bằng chứng để xóa frame hay kết luận mất gói.',70,615,1120,60,24,true);

  s=page('9. Kiểm chứng một đoạn giữ nguyên dài',source('cell06_colab_output.txt','cell06_01_long_repeat.png'),
    'Ví dụ ALL_3 được chọn là run dài nhất từ Cell 5, train_02 [1355,40,1356,64), 62 frame. Frame đầu tới cuối cách 1,22 giây. Nó nằm trong ADL Faire_the, không chạm nhãn fall hay vùng điểm nối đã kiểm tra. Vùng tím là run chọn. Raw giữ profile và signed adjacent difference bằng 0 trong run. Điều này chứng minh CIR giữ nguyên theo từng radar, không chứng minh nguyên nhân là mất gói hoặc người không cử động. Hình có thang màu riêng cho raw và difference, cùng thang giữa radar trong mỗi cột.');
  await img(s,'cell06_01_long_repeat.png',64,150,790,520,'Kiểm chứng run ALL_3 dài nhất trên train');
  para(s,'train_02','62 frame liên tiếp giữ nguyên ở cả ba radar.',880,183,330,26);
  para(s,'Nằm trong hoạt động pha trà','Không chạm nhãn té hoặc điểm nối đang xét.',880,355,330,25);
  txt(s,'Ta xác nhận hiện tượng, còn nguyên nhân vẫn để mở.',880,541,330,110,26,true);

  s=page('10. Điểm nối có thể tạo biến thiên lớn',source('cell05_colab_output.txt','cell06_colab_output.txt','cell06_02_junction_29171.png')+'\nC:/workspace/project/ABC2027/data/scripts/build_streams.py',
    'Cell 5: 1.745 điểm nối trên train, có 1.645 so sánh cục bộ hợp lệ trên mỗi radar. Median tỷ số P95 RMS sai phân gần nối / đối chứng cục bộ là 4,317396 ở 29171, 1,376304 ở 29444, 1,828400 ở 30722. Đây là median các tỷ số ghép cặp, khác với tỷ số median nhóm ở Cell 7. Code generator crossfade tuyến tính khoảng 0,2 giây. Ví dụ Cell 6 train_06 1162,62–1162,82 đọc sách sang đánh răng, không có nhãn té. Tỷ số riêng radar 29171 là 6,6461. Ví dụ chọn theo quantile 90% nên không đại diện. Chưa có detector để đo báo động giả, chưa chứng minh toàn bộ biến thiên do phép ghép.');
  await img(s,'cell06_02_junction_29171.png',64,151,790,520,'Điểm nối ADL đọc sách sang đánh răng');
  txt(s,'Tỷ số gần nối / đối chứng',885,165,326,60,25,true);
  table(s,[['Radar','Trung vị'],['29171','4,32 lần'],['29444','1,38 lần'],['30722','1,83 lần']],885,237,326,224,[163,163],23);
  txt(s,'1.645 so sánh cục bộ hợp lệ mỗi radar trên train.',885,486,326,80,23);
  txt(s,'Biến thiên lớn ở ADL là một negative khó cần lưu ý.',885,586,326,80,24,true);

  s=page('11. Té và sinh hoạt vẫn chồng lấp tín hiệu',source('cell07_colab_output.txt','cell07_window_distributions_original.png'),
    'Cửa sổ 2 giây, 100 frame, 99 cặp sai phân bên trong. Một cửa sổ giữa mỗi fall. ADL lấy lưới không chồng, chỉ vùng ADL thuần theo composition, ngoài mọi fall ±2 giây. 186 evaluable, 173 ignored, 5.224 ADL interior, 1.416 ADL junction, 947 buffer. Hàng trên ECDF của P95 RMS sai phân, càng phải thường càng lớn. Hàng dưới ECDF tỷ lệ cặp giống hệt. ECDF là phần mẫu không lớn hơn giá trị x, không phải ROC/accuracy. Median fall/interior theo ba radar xấp xỉ 1,89/3,22/3,10. 29171 có median junction lớn hơn median fall evaluable. Phân bố giao nhau nên một ngưỡng đơn cần kiểm chứng, chưa có precision/recall. ADL chọn ở đây không bao phủ toàn bộ negative khi chạy stream.');
  await img(s,'cell07_window_distributions_original.png',64,149,1152,465,'ECDF biến thiên và tỷ lệ frame lặp của các nhóm cửa sổ train');
  txt(s,'Cửa sổ 2 giây trên train. Đường càng sang phải, giá trị thường càng lớn.',70,623,1130,29,22);
  txt(s,'Té thường biến thiên mạnh hơn ADL nội bộ, nhưng năng lượng chưa đủ để phân biệt chắc chắn.',70,655,1130,30,23,true);

  s=page('12. Radar phản ứng mạnh thay đổi theo vị trí',source('cell07_colab_output.txt','cell07_fall_position_distributions_original.png'),
    'Bảng là median P95 RMS sai phân trong cửa sổ fall evaluable, đơn vị CIR gốc. D1 n89, D2 n81, D3 n16. 29444 có median lớn nhất D1, 30722 D2, 29171 D3. Chỉ nói phản ứng lớn theo median nhóm, không nói radar tốt nhất cho detection hay thắng mọi event. Hình gốc gồm cả evaluable và ignored theo vị trí, nét liền/nét đứt. D3 n16 nên ECDF bước 6,25%, không chứng minh lượng tử hóa. Kết hợp ba radar là hướng thử, chưa chứng minh max/attention hơn averaging. Không dùng dataset label để chọn radar ở test.');
  table(s,[['Vị trí','n','29171','29444','30722'],['Dataset 1','89','1,787 × 10⁻⁵','5,534 × 10⁻⁴','4,746 × 10⁻⁵'],['Dataset 2','81','4,385 × 10⁻⁵','9,599 × 10⁻⁵','1,160 × 10⁻³'],['Dataset 3','16','1,277 × 10⁻⁴','3,036 × 10⁻⁵','1,949 × 10⁻⁵']],64,154,1152,205,[275,85,264,264,264],23);
  await img(s,'cell07_fall_position_distributions_original.png',64,375,1152,242,'Phân bố tín hiệu theo vị trí và trạng thái nhãn');
  txt(s,'Ta có lý do để giữ đủ ba radar. Cách kết hợp tốt nhất vẫn cần thí nghiệm.',70,641,1130,36,25,true);

  s=page('13. Ignored cần được xem riêng',source('cell02_colab_output.txt','cell07_analysis.md'),
    'Ignored gồm quality low hoặc needs_review hoặc explicit ignore theo evaluator. Không đổi ignored thành negative, cũng chưa quyết định loại toàn bộ khỏi training. Nhóm D3 chiếm 104/173=60,1% ignored nhưng chỉ16/186=8,6% evaluable. Median phần cửa sổ thuộc fall là0,91eval và0,73ignored, làm khác context. D1/radar29444 median ignored6,805e-4 cao hơn evaluable5,534e-4 khoảng23%. D3/radar29171 median evaluable1,277e-4 so ignored3,657e-5 khoảng3,49lần. Vì vậy chất lượng, vị trí, thời lượng và context trộn nhau. Không thể giải thích mọi khác biệt chỉ bằng nhãn quality.');
  table(s,[['Điều quan sát','Evaluable','Ignored'],['Số event train','186','173'],['Tỷ trọng Dataset 3 trong nhóm','8,6%','60,1%'],['Trung vị phần cửa sổ nằm trong nhãn té','91%','73%']],64,164,1152,242,[660,246,246],25);
  para(s,'Ignored không phải lúc nào cũng yếu hơn','Ở Dataset 1, radar 29444 có median ignored còn cao hơn evaluable khoảng 23%.',70,451,1110,26);
  txt(s,'Khác biệt còn đi cùng vị trí và độ dài nhãn. Ta chưa quy mọi khác biệt cho chất lượng.',70,606,1110,65,25,true);

  s=page('14. Mất cân bằng lớn nhất nằm ở thời gian',source('cell08_colab_output.txt','cell08_analysis.md'),
    'Tỷ lệ dùng hợp các khoảng để không đếm trùng. Ignored-only trừ phần overlap evaluable, evaluable ưu tiên. Không tính padding evaluator ±2s. Ngoài nhãn fall chưa được xác minh toàn bộ là ADL sạch. Train evaluable360,16s=6,00phút, ignored295,88s, all656,04s. Val134,64/112,80/247,44s. Ngoài/allfall32,9228:1train và28,8084:1val. Ngoài/eval~59,97:1/52,94:1, không trực tiếp là class weight hoặc tỷ lệ batch. Chute01–04 tổngtrain90/90/89/90, eval42/52/51/41, chỉ lệch nhẹ hơn thời gian. Biểu đồ số phần trăm giữ các nhóm nhỏ đúng tỷ lệ, bảng bên dưới cho giá trị đọc được.');
  const ch=s.charts.add('bar',{position:{left:64,top:157,width:1152,height:240},categories:['Train','Val'],series:[{name:'Ngoài nhãn té',values:[97.0521,96.6452],fill:'#CFCFCF'},{name:'Té evaluable',values:[1.6184,1.8254],fill:'#B34B4B'},{name:'Té ignored-only',values:[1.3295,1.5293],fill:'#C59B4C'}],barOptions:{direction:'bar',grouping:'stacked',overlap:100,gapWidth:65},hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:20,fill:'#111111'}},xAxis:{textStyle:{fontSize:22,fill:'#111111'},line:{fill:'#999999',width:1}},yAxis:{min:0,max:100,majorUnit:20,numberFormatCode:'0"%"',textStyle:{fontSize:19,fill:'#111111'},majorGridlines:{fill:'#E5E5E5',width:1}},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF'});
  table(s,[['Tỷ lệ thời gian','Train','Val'],['Ngoài mọi nhãn té','97,05%','96,65%'],['Té evaluable','1,62%','1,83%'],['Té ignored-only','1,33%','1,53%']],64,411,1152,191,[650,251,251],24);
  txt(s,'Train chỉ có khoảng 6 phút té evaluable trong hơn 6 giờ dữ liệu.',70,622,1130,35,26,true);
  txt(s,'Bốn loại Chute01–04 tương đối cân bằng. Không lấy tỷ lệ thời gian làm class weight ngay.',70,660,1130,26,21);

  s=page('15. Nhãn té xuất hiện rất ngắn trên stream dài',source('cell08_fall_timeline_original.png','cell08_analysis.md'),
    'Mỗi hàng là stream riêng bắt đầu từ0. Đỏevaluable, vàngignored, xámngoàifall. Vạch té có chiều rộng thật, ở thang~30phút chúng rất nhỏ. train12~18,93phút và val04~5,19phút thực sự ngắn hơn. Vùng trắng sau thanh là ngoài thời lượng stream, không tính background. Timeline không chứng minh các event độc lập, ngẫu nhiên hoặc tự nhiên liên tục. Dữ liệu vẫn là chuỗi ghép. Validation phải chạy full-stream và dùng thời lượng thực khi tính falsealarmsperhour.');
  await img(s,'cell08_fall_timeline_original.png',64,153,1152,488,'Timeline các nhãn té của 18 stream');
  txt(s,'Mỗi hàng là một stream riêng. Vùng trắng sau thanh nằm ngoài thời lượng stream.',70,648,1130,36,23);

  s=page('16. Những giới hạn cần giữ trong đầu',source('cell07_analysis.md')+'\nC:/workspace/project/ABC2027/data/README.md',
    '5.224 ADL interior windows thuộc90 source paths, không phải5.224ghiđộc lập. Faire_pates_5.json góp240windows trên13stream. Reusepathchưa chứngminh sameframes/leakage. Audit sourcepath vàsourceintervaltrainval cònpending. Sourcebalanced ADLmedian1,618e-5/4,889e-5/2,715e-5 gầnwindowmedians. Không so junctionsourcebalanced trực tiếp: đãbỏ1117/1416multisourcewindows. README ghi biênnhãnuncertainty±0,5–1s vàpre-fallcontext dễphân biệtADL. Điều này cảnh báo shortcutvịtrí/ngunguồn, khôngphải chúngta đã đoAUCởEDA này. Trongbáocáo khoa họcphảigiớihạnkếtluận ở syntheticstreamscủachallenge, khôngkhẳngđịnh triểnkhai thực tế.');
  table(s,[['Giới hạn','Ý nghĩa với kết quả sau này'],['Nguồn có thể được dùng lại','5.224 cửa sổ ADL nội bộ chỉ thuộc 90 file nguồn'],['Chưa audit overlap nguồn train / val','Cần so cả đường dẫn và khoảng thời gian nguồn'],['Stream ghép, vị trí té cố định','Mô hình có thể học dấu vết nguồn hoặc bối cảnh'],['Mốc nhãn có bất định ±0,5–1 giây','Sai lệch nhỏ cũng ảnh hưởng định vị event'],['Val thiếu evaluable ở vị trí 3','Điểm tổng chưa mô tả đủ mọi vị trí']],64,164,1152,401,[495,657],25);
  txt(s,'Nhiều cửa sổ hơn chưa tự tạo ra nhiều lần ghi độc lập hơn.',70,612,1130,44,28,true);

  s=page('17. Kết luận EDA và bước tiếp theo',source('cell08_analysis.md')+'\nC:/workspace/project/ABC2027/data/src/abc2027/evaluate.py',
    'EDA tổng quát đủ để chuyển sang baseline sau auditnguồntrainval. Hành độngchưa triểnkhaitrongbáocáonày. Mục tiêu chínhmean eventF1tIoU0,1/0,3/0,5; tiebreakmedianabsstarterrorat0,3 rồiFA/h. Chọn sampling/loss saukhiđếm labeltargetthựccủawindows. Không balanceval. Kết hợp3radar làgiảthuyết có căn cứtừEDA, vẫn cầnablation. Ignoredmaskphùhợpevaluator. Negativekhó gồmsinhhoạtchuyểnđộng/junction, khôngdùngcompositionchevùngtest. Sau baseline, xemmissedfalls,falsealarms,vàerrorsđịnhvịđểquyếtđịnh EDA sâu hơn. Không cóarchitecturevalidated, top-scoreclaim hoặcF1đãđạtởđây.');
  table(s,[['EDA cho thấy','Việc cần làm'],['File và timestamp qua các kiểm tra','Audit nguồn train / val trước baseline'],['Mỗi vị trí phản ứng radar khác nhau','Giữ ba radar và thử các cách kết hợp'],['Té hiếm, ADL và điểm nối có thể mạnh','Thiết kế sampling, giữ negative khó'],['Nhãn ignored và vị trí 3 cần thận trọng','Tách mask, theo dõi kết quả theo nhóm'],['Event té thường chỉ khoảng 2 giây','Học định vị đầu / cuối, đánh giá full-stream']],64,159,1152,367,[545,607],25);
  txt(s,'Điểm chính: mean event F1 tại tIoU 0,1 / 0,3 / 0,5.',70,562,1130,38,26,true);
  txt(s,'Ta đã đủ EDA tổng quát để đi tiếp. Bước gần nhất là audit nguồn, rồi chạy baseline.',70,619,1130,58,26);

  s=page('Phụ lục A. Hai vị trí té còn lại',source('cell03_02_train_00_0021.png','cell03_03_train_01_0124.png','cell03_colab_output.txt'),
    'Hai ảnhgốc từColab, cùngcáchvẽCell3. TráiDataset2Chute01evaluabletrain00_0021GT241,36–243,36. PhảiDataset3Chute01evaluabletrain01_0124GT1541,40–1543,06. Trongvídụtrái radar30722 cófallRMSmean1,079e-3 lớnhơn291715,684e-5 và294444,835e-5. Phảiradar291711,595e-4 so294441,354e-5 và307221,818e-5. Chỉ làvídụ quan sát, thốngkêCell7 củngcố ởcấpnhóm.',true);
  txt(s,'Dataset 2, evaluable',64,155,550,35,25,true);
  txt(s,'Dataset 3, evaluable',666,155,550,35,25,true);
  await img(s,'cell03_02_train_00_0021.png',64,205,550,352);
  await img(s,'cell03_03_train_01_0124.png',666,205,550,352);
  txt(s,'Radar 30722 phản ứng rõ trong ví dụ này.',64,580,550,65,24);
  txt(s,'Radar 29171 phản ứng rõ trong ví dụ này.',666,580,550,65,24);

  s=page('Phụ lục B. Té ignored và hoạt động đi bộ',source('cell03_04_train_05_0105.png','cell03_05_train_03_0091.png','cell03_colab_output.txt'),
    'TráiDataset3lowqualityignoredChute04train05_0105GT1123,62–1124,94. PhảiADLMarchertrain03_0091. Cácscaleđượccelldùngvàcửa sổkhácnhau, khôngtựsođộđậmmàubằngmắt đểxếploạiquality. RawabsP99 của30722trái1,749e-2 dùfallRMSmean6,568e-5, nhắcrawamplitudevàmotionkhácnhau. Đi bộvẫncónănglượngbiếnthiênmạnhtrên29444. Khôngdùng haiảnhđểướctínhkhảnăngphânloại.',true);
  txt(s,'Dataset 3, low quality, ignored',64,155,550,35,25,true);
  txt(s,'ADL: đi bộ',666,155,550,35,25,true);
  await img(s,'cell03_04_train_05_0105.png',64,205,550,352);
  await img(s,'cell03_05_train_03_0091.png',666,205,550,352);
  txt(s,'Nhãn ignored vẫn là nhãn té cần xử lý riêng.',64,580,550,70,24);
  txt(s,'Sinh hoạt cũng có thể tạo biến thiên lớn.',666,580,550,70,24);

  s=page('Phụ lục C. Phân bố nhãn và thống kê điểm nối',source('cell02_plots_original.png','cell05_plot_original.png'),
    'HìnhtrênlàCell2nhãn/durationgốctừColab. HìnhdướilàCell5repeat/junction. Haiảnhlàchứngcứbổsung chocácbảngnativeởphầnchính. Khôngghépcácđơnsốquansátthànhsốsubject. Tỷsốnear/interiorpooledtheostreamvàtỷsốcụcbộghépcặpquanhjoinlàhaiước lượngkhácnhau, phảiđọcđúngnhãntrụcvàbảngnguồn.',true);
  txt(s,'Cell 2: nhãn và thời lượng',64,151,1152,30,23,true);
  await img(s,'cell02_plots_original.png',64,187,1152,213);
  txt(s,'Cell 5: frame lặp và biến thiên quanh điểm nối',64,418,1152,30,23,true);
  await img(s,'cell05_plot_original.png',64,451,1152,217);

  s=page('Phụ lục D. Một điểm nối có bối cảnh phức tạp hơn',source('cell06_03_junction_30722.png','cell06_colab_output.txt'),
    'Ví dụtrain11join462,98–463,18, chọnradar30722ởquantile90%ratio4,9931. Radar29444ratio7,8448,291711,1440. Cójointrước461,82–462,02; đối chứngtráibịloạinênchỉcòn50framebênphải,29nearframes. Metadata: rửatay449,66–462,02, dọnnhà461,82–463,18, nấumì462,98–476,04. Chuyểnđộngcótrướcđiểmnốinênkhônggántấtcảnănglượngchocrossfade. CácvídụCell6chọncóchủđích, khôngđạidiệntỷlệtoàntập.',true);
  await img(s,'cell06_03_junction_30722.png',64,149,790,520);
  para(s,'Hai điểm nối gần nhau','Đối chứng chỉ còn ở phía sau điểm nối đang xét.',880,185,330,25);
  para(s,'Chuyển động đã có từ trước','Khó tách riêng ảnh hưởng của phép ghép và hoạt động.',880,365,330,25);
  txt(s,'Ví dụ này giúp giữ sự thận trọng khi giải thích tỷ số.',880,551,330,100,25,true);

  s=page('Phụ lục E. Toàn cảnh mất cân bằng nhãn',source('cell08_imbalance_overview_original.png','cell08_colab_output.txt'),
    'ẢnhgốcCell8gồmmấtcânbằngthờilượng,vịtrívàloạité. Tổngloạitétrain90/90/89/90 vàval30/30/30/29. Evaluabletrain42/52/51/41,val14/19/20/14. OutsideallfallkhôngtựlàADLsạch. Thờilượngignored-onlychưabaogồmpaddingevaluator. Giữảnhgốcđểđốichiếuđầyđủvớicácbảngđãtómtắt.',true);
  await img(s,'cell08_imbalance_overview_original.png',64,151,1110,520);
  return {slideCount:slides.length,mainSlides:17,appendixSlides:5};
}
