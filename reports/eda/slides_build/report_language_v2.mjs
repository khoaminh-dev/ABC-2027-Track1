export async function reviseReportLanguage(presentation) {
  const slides=presentation.slides.items;
  const replaceShape=(index,match,value)=>{
    const shape=slides[index].shapes.items.find(s=>s.text?.toString().includes(match));
    if(!shape)throw new Error('Không tìm thấy nội dung: '+match);
    shape.text=value;
  };
  replaceShape(2,'3. Quá trình EDA','3. Phạm vi và phương pháp khảo sát');
  replaceShape(2,'Ta kiểm tra dữ liệu trước','Kiểm tra kỹ thuật trên train và val. Phân tích sâu tín hiệu chỉ dùng train.');
  const tables=(await presentation.inspect({kind:'table',maxChars:30000})).ndjson.split('\n').filter(Boolean).map(line=>JSON.parse(line));
  const oldTable=tables.find(t=>t.slideIndex===2);
  if(!oldTable)throw new Error('Không tìm thấy bảng phương pháp khảo sát');
  presentation.delete(oldTable.id);
  const values=[
    ['Hạng mục khảo sát','Nội dung thực hiện'],
    ['Dữ liệu và nhãn','Kiểm kê stream, kiểm tra khoảng nhãn và cờ đánh giá'],
    ['Đặc điểm tín hiệu','Đối chiếu tín hiệu té và sinh hoạt trên ba radar'],
    ['Chất lượng kỹ thuật','Quét đủ 18 stream: giá trị CIR và mốc thời gian'],
    ['Frame lặp và điểm nối','Đo tỷ lệ lặp, so với vùng đối chứng và xem ví dụ'],
    ['Khác biệt theo vị trí','So sánh cửa sổ 2 giây, phân tầng vị trí và trạng thái nhãn'],
    ['Mất cân bằng nhãn','Đo thời lượng, số event và phân bố dọc stream']
  ];
  const t=slides[2].tables.add({rows:values.length,columns:2,left:64,top:163,width:1152,height:434,columnWidths:[350,802],values});
  t.styleOptions={headerRow:false,bandedRows:false};
  t.borders.assign({fill:'#888888',width:0.7,style:'solid'});
  for(let r=0;r<values.length;r++)for(let c=0;c<2;c++){
    const cell=t.getCell(r,c);cell.fill=r===0?'#EEEEEE':'#FFFFFF';
    cell.text.style={typeface:'Times New Roman',fontSize:24,bold:r===0,color:'#111111',alignment:'left',verticalAlignment:'middle',insets:{left:12,right:12,top:7,bottom:7}};
  }
  replaceShape(19,'Cell 2: nhãn và thời lượng','Phân bố nhãn và thời lượng té');
  replaceShape(19,'Cell 5: frame lặp và biến thiên quanh điểm nối','Frame lặp và biến thiên quanh điểm nối');
  const notes={
    2:'Khảo sát gồm kiểm kê dữ liệu và nhãn, quan sát ví dụ tín hiệu, kiểm tra kỹ thuật, phân tích frame lặp và điểm nối, so sánh té với sinh hoạt, rồi tổng hợp mức mất cân bằng. Kiểm tra kỹ thuật bao phủ toàn bộ 18 stream train và val. Phân tích sâu tín hiệu chỉ sử dụng train. Báo cáo chưa thử kiến trúc hoặc chọn ngưỡng cho mô hình.',
    5:'Ví dụ train_01_0055 thuộc Dataset 1, Chute03, evaluable. Nhãn té kéo dài từ 631,22 đến 632,78 giây. Đây là ví dụ có chủ đích, không đại diện toàn tập. Các panel thể hiện cùng một cửa sổ qua ba radar. CIR gốc chứa nền tĩnh. Cột bên phải hiển thị phần dư sau loại nền EMA nhân quả với hằng số thời gian 1 giây. Trong nhãn té, radar 29444 có RMS phần dư lớn hơn hai radar còn lại. Giá trị này chưa phải SNR hoặc điểm phát hiện.',
    6:'Kiểm tra kỹ thuật đọc đủ CIR của toàn bộ 18 stream theo từng phần. Không thấy NaN/Inf, frame toàn 0 hay timestamp không tăng, sai bước hoặc lệch lưới theo các tiêu chí đã kiểm tra. Sai số lưới lớn nhất khoảng 2,27e-13 giây, ở mức số học. Kết quả chưa chứng minh nhãn hoàn toàn đúng hoặc quá trình thu không có lỗi. Tỷ lệ cặp frame giống hệt khoảng 24–28% theo stream và radar là lý do khảo sát sâu hiện tượng lặp.',
    8:'Ví dụ ALL_3 là đoạn giữ nguyên đồng thời dài nhất quan sát trên train, ở train_02 [1355,40,1356,64), gồm 62 frame. Frame đầu và cuối cách nhau 1,22 giây. Đoạn này nằm trong hoạt động pha trà, không chạm nhãn té hoặc vùng điểm nối đã kiểm tra. Vùng tím đánh dấu khoảng được chọn. Profile CIR giữ nguyên và sai phân giữa frame liền nhau bằng 0 trong đoạn. Quan sát xác nhận hiện tượng giữ nguyên theo từng radar, còn nguyên nhân mất gói hay người không cử động chưa rõ. Hai cột có thang màu riêng, mỗi cột dùng chung thang giữa các radar.',
    9:'Trên train có 1.745 điểm nối, với 1.645 so sánh cục bộ hợp lệ ở mỗi radar. Trung vị tỷ số P95 RMS sai phân gần nối / đối chứng cục bộ lần lượt là 4,317396 ở 29171, 1,376304 ở 29444 và 1,828400 ở 30722. Đây là trung vị của các tỷ số ghép cặp. Phép so sánh khác với tỷ số trung vị giữa các nhóm cửa sổ trong phần té và sinh hoạt. Bộ tạo stream trộn tuyến tính khoảng 0,2 giây ở điểm nối. Ví dụ train_06 ở 1162,62–1162,82 giây chuyển từ đọc sách sang đánh răng, không có nhãn té. Tỷ số riêng radar 29171 là 6,6461. Ví dụ chọn gần phân vị 90%, không đại diện toàn tập. Chưa có detector để đo báo động giả và chưa tách riêng toàn bộ ảnh hưởng của phép ghép.',
    17:'Hai hình dùng cùng cách biểu diễn CIR gốc và phần dư sau loại nền EMA nhân quả. Bên trái là train_00_0021, Dataset 2, Chute01 evaluable, nhãn 241,36–243,36 giây. Bên phải là train_01_0124, Dataset 3, Chute01 evaluable, nhãn 1541,40–1543,06 giây. Trong ví dụ trái, radar 30722 có RMS phần dư trung bình trong khoảng té lớn nhất. Ví dụ phải, radar 29171 lớn nhất. Hai ví dụ có chủ đích. Phần thống kê theo vị trí trong báo cáo mới mô tả xu hướng ở cấp nhóm.',
    18:'Bên trái là train_05_0105, Dataset 3, Chute04 low quality và ignored, nhãn 1123,62–1124,94 giây. Bên phải là train_03_0091, hoạt động đi bộ. Mỗi hình giữ nguyên thang hiển thị của phép khảo sát tín hiệu. Không so độ đậm màu để kết luận chất lượng giữa hai hình. Biên độ CIR gốc và mức biến thiên là hai đại lượng khác nhau. Đi bộ cũng có thể tạo biến thiên rõ trên radar 29444. Hai ví dụ chưa cho phép ước tính khả năng phân loại.',
    19:'Hình trên mô tả phân bố nhãn và thời lượng té. Hình dưới mô tả frame lặp và biến thiên quanh điểm nối. Các hình giữ số liệu gốc để đối chiếu phần tóm tắt. Số đoạn nguồn chưa tương đương số người. Thống kê gộp theo stream và tỷ số ghép cặp đối chứng cục bộ quanh từng điểm nối là hai phép tính khác nhau, cần đọc đúng nhãn của từng panel.',
    20:'Ví dụ train_11 có điểm nối 462,98–463,18 giây. Radar 30722 được chọn gần phân vị 90% của tỷ số gần nối / đối chứng, với giá trị 4,9931. Radar 29444 có tỷ số 7,8448, radar 29171 là 1,1440. Có điểm nối trước đó ở 461,82–462,02 giây. Đối chứng bên trái bị loại, còn 50 frame bên phải và 29 frame gần điểm nối. Chuỗi nguồn đi từ rửa tay, qua một đoạn dọn nhà ngắn rồi nấu mì. Chuyển động đã có trước điểm nối, nên chưa thể gán toàn bộ biến thiên cho crossfade. Các ví dụ kiểm chứng có chủ đích, chưa đại diện tỷ lệ toàn tập.',
    21:'Hình đặt cạnh nhau mức mất cân bằng theo thời lượng, vị trí và loại té. Tổng event theo loại của train là 90/90/89/90, val là 30/30/30/29. Evaluable train là 42/52/51/41, val là 14/19/20/14. Ngoài nhãn té chưa được xác minh là ADL sạch hoàn toàn. Thời lượng ignored-only chưa gồm vùng đệm evaluator. Hình giữ toàn cảnh để đối chiếu các bảng tóm tắt ở phần chính.'
  };
  for(const [index,text]of Object.entries(notes)){
    const sl=slides[Number(index)];
    const suffix=sl.speakerNotes.text.split('\n\nNguồn:')[1];
    sl.speakerNotes.text=text+'\n\nNguồn:'+suffix;
  }
  return [2,5,6,8,9,17,18,19,20,21];
}
