export async function polish(presentation, fs) {
  function replace(page, before, after) {
    const s=presentation.slides.items[page-1];
    const q=s.shapes.items.find(q=>q.text.toString()===before);
    if(!q)throw new Error(`Text not found on page ${page}: ${before.slice(0,60)}`);
    q.text.replace(before,after);
    return q;
  }
  replace(13,'Để so sánh nhiều đoạn dữ liệu, ta cần một chỉ số giống nhau cho mọi đoạn.','Ta dùng cùng một cách đo để so sánh mức thay đổi của các đoạn tín hiệu.');
  replace(15,'Đỏ: 186 đoạn giữa nhãn té.\nXanh: 5.224 đoạn sinh hoạt xa chỗ ghép.\nTím: 1.416 đoạn sinh hoạt gần chỗ ghép.\n\nỞ radar 29171, cột tím cao hơn cột đỏ.','Đỏ: té dùng chấm, 186 đoạn.\nXanh: sinh hoạt xa nối, 5.224 đoạn.\nTím: sinh hoạt gần nối, 1.416 đoạn.\n\nVới radar 29171, nhóm gần nối có trung vị cao hơn nhóm té.');
  replace(16,'Chú giải màu: đỏ là té dùng để chấm, vàng là té bỏ qua khi chấm. Xanh là sinh hoạt xa chỗ ghép, tím là sinh hoạt gần chỗ ghép. Xám là nhóm sinh hoạt trong vùng đệm của cách lấy mẫu.','Chú giải màu: đỏ là té dùng để chấm, vàng là té bỏ qua khi chấm. Xanh: đoạn sinh hoạt cách chỗ ghép ít nhất 1 giây. Tím: cách không quá 0,20 giây. Xám: khoảng giữa hai nhóm trên.');
  replace(23,'23. Các đoạn té có tỷ lệ khung hình lặp thấp hơn ở trung vị','23. Tỷ lệ tín hiệu lặp khác nhau giữa té và sinh hoạt');
  const q=replace(26,'Các vạch té mỏng vì nhãn chỉ dài vài giây. Đánh giá trên toàn chuỗi mới thấy được các lần báo nhầm ngoài nhãn té.','Mỗi lần té chỉ dài vài giây. Cần đánh giá trên toàn chuỗi để kiểm tra cả những lần báo nhầm.');
  q.position={left:70,top:635,width:1130,height:44};q.text.style={typeface:'Times New Roman',fontSize:23,bold:true,color:'#111111',insets:0,wrap:'square'};
  const t11=presentation.slides.items[10].tables.items[0];
  t11.getCell(5,1).value='Gần 0 (khoảng 2,27 × 10⁻¹³ giây)';
  t11.getCell(5,1).text.style={typeface:'Times New Roman',fontSize:23,color:'#111111',alignment:'center',verticalAlignment:'middle',insets:{left:12,right:12,top:8,bottom:8}};
  const t29=presentation.slides.items[28].tables.items[0];
  t29.getCell(1,1).value='Thời gian hai đoạn giao nhau chia cho tổng thời gian có ít nhất một đoạn';
  t29.getCell(2,0).value='Một lần phát hiện đúng';
  t29.getCell(2,1).value='Độ trùng đạt ngưỡng chấm. Mỗi dự đoán chỉ ghép với tối đa một nhãn';
  replace(29,'tIoU càng cao thì yêu cầu khớp thời gian càng chặt. Đánh giá phải dùng đầy đủ chuỗi val và đúng quy tắc bỏ qua nhãn.','Sau khi xét vùng bỏ qua: báo nhầm là dự đoán không ghép đúng nhãn nào. Bỏ sót là nhãn chấm không có dự đoán đúng.').text.style={typeface:'Times New Roman',fontSize:21,color:'#111111',insets:0,wrap:'square'};
  const t30=presentation.slides.items[29].tables.items[0];
  t30.getCell(4,0).value='Các lần té bị bỏ qua vẫn nằm trong dữ liệu';
  t30.getCell(4,1).value='Không tự gán các vùng này thành ví dụ không té';
  const c31=presentation.slides.items[30].charts.items[0];
  c31.series.getItemAt(0).name='Trong cả đoạn dữ liệu';
  c31.series.getItemAt(1).name='Trong nhãn té';
  replace(31,'Dùng cùng cách lọc nền như ví dụ ba radar trước đó.\n\nVới radar 30722, đỉnh của toàn đoạn xem cao gấp 20,5 lần đỉnh trong nhãn té.','Sau khi trừ nền, ta tìm giá trị lớn nhất trong cả đoạn dữ liệu và riêng trong nhãn té.\n\nVới radar 30722, giá trị thứ nhất cao gấp 20,5 lần giá trị thứ hai.');
  replace(31,'“Toàn đoạn xem” bao gồm cả nhãn té. Hai cột đo trên các khoảng có phần thời gian chung.','Cả đoạn dữ liệu bao gồm nhãn té. Giá trị lớn nhất của radar 30722 nằm ở phần ngoài nhãn.');
  presentation.slides.items.forEach(sl=>{
    sl.speakerNotes.text=(sl.speakerNotes.text||'').replaceAll('C:/workspace/project/ABC2027/ABC2027_EDA.ipynb','C:/workspace/project/ABC2027/notebooks/01_EDA_Colab.ipynb');
  });
  const copy=presentation.slides.items.map((sl,i)=>({page:i+1,text:sl.shapes.items.map(q=>q.text.toString()).filter(Boolean)}));
  await fs.writeFile('C:/workspace/project/ABC2027/reports/eda/slides_build/revised_copy_v4.json',JSON.stringify(copy,null,2));
  return {pages:copy.length,polished:[11,13,15,16,23,26,29,30,31]};
}
