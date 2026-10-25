export async function revise(presentation, fs) {
  const ROOT='C:/workspace/project/ABC2027/reports/eda/2026-10-21';
  const FONT='Times New Roman', BLACK='#111111', RED='#B04444', GOLD='#BA8934', BLUE='#2678B2', GREEN='#32945B', GRAY='#BDC5CD';
  presentation.slides.keep([0,1,2,3]);
  const txt=(s,text,x,y,w,h,size=25,bold=false,color=BLACK,align='left')=>{
    const q=s.shapes.add({geometry:'textbox',name:text.slice(0,65),position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});
    q.text=text;q.text.style={typeface:FONT,fontSize:size,bold,color,alignment:align,verticalAlignment:'top',autoFit:'none',insets:0,wrap:'square'};return q;
  };
  function page(title,sources,notes='') {
    const s=presentation.slides.add();s.background.fill='#FFFFFF';
    const n=presentation.slides.items.length;
    txt(s,'KHẢO SÁT DỮ LIỆU UWB CHO PHÁT HIỆN TÉ NGÃ',64,28,1152,32,23,true,BLACK,'center');
    txt(s,title,64,82,1152,40,30,true);
    s.shapes.add({geometry:'line',position:{left:64,top:130,width:1152,height:0},line:{fill:'#777777',width:1}});
    txt(s,'ABC2027 · EDA ngày 21/10/2026',64,688,1000,20,15,false,'#555555');
    txt(s,String(n),1165,686,50,22,16,false,'#555555','right');
    s.speakerNotes.text=notes+'\n\nNguồn:\n'+sources.map(f=>f.includes(':/')?f:ROOT+'/'+f).join('\n');return s;
  }
  function table(s,values,y=170,widths=[620,266,266],size=25,h=300) {
    const t=s.tables.add({rows:values.length,columns:values[0].length,left:64,top:y,width:1152,height:h,values,columnWidths:widths});
    t.styleOptions={headerRow:false,bandedRows:false};t.borders.assign({fill:'#888888',width:.7,style:'solid'});
    for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++) {
      const a=t.getCell(r,c);a.fill=r===0?'#EEEEEE':'#FFFFFF';
      a.text.style={typeface:FONT,fontSize:size,bold:r===0,color:BLACK,alignment:c===0?'left':'center',verticalAlignment:'middle',insets:{left:12,right:12,top:8,bottom:8}};
    }return t;
  }
  const sideSlides=new Set();
  function side(s,headline,observation,meaning,caveat='') {
    sideSlides.add(s);
    txt(s,headline,850,172,366,70,28,true);
    txt(s,observation.replaceAll('\n\n','\n'),850,253,366,170,25);
    txt(s,meaning,850,441,366,133,25,true);
    if(caveat)txt(s,caveat,850,590,366,82,21,false,'#444444');
  }
  function bottom(s,text) {txt(s,text,70,sideSlides.has(s)?605:625,sideSlides.has(s)?740:1140,sideSlides.has(s)?78:52,24,true);}
  function chart(s,categories,series,{max,unit='',stacked=false,percent=false,format='0.0',labels=true,horizontal=false,full=false,min=0}={}) {
    const ch=s.charts.add('bar',{
      position:{left:64,top:165,width:full?1152:750,height:full?410:425},categories,series,
      barOptions:{direction:horizontal?'bar':'column',grouping:stacked?'stacked':'clustered',gapWidth:65,overlap:stacked?100:undefined},
      hasLegend:series.length>1,legend:{position:'bottom',textStyle:{fontSize:22,fill:BLACK}},
      xAxis:{textStyle:{fontSize:24,fill:BLACK},line:{fill:'#999999',width:1}},
      yAxis:{min,max,title:unit?{text:unit,textStyle:{fontSize:23,fill:BLACK}}:undefined,numberFormatCode:percent?'0"%"':format,textStyle:{fontSize:22,fill:BLACK},majorGridlines:{fill:'#DDDDDD',width:1}},
      dataLabels:{showValue:labels,position:stacked?'center':'outEnd',numberFormatCode:format,textStyle:{fontSize:23,fill:BLACK}},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF'
    });
    for(const st of [ch.legend?.textStyle,ch.xAxis?.textStyle,ch.yAxis?.textStyle,ch.dataLabels?.textStyle])if(st)st.typeface=FONT;
    return ch;
  }
  async function crop(s,file,rect,x,y,w,h,alt) {
    const sizes={
      'cell07_window_distributions_original.png':[1611,811],
      'cell06_01_long_repeat.png':[1609,1211],
      'cell06_02_junction_29171.png':[1609,1211],
      'cell06_03_junction_30722.png':[1609,1211]
    };
    const [iw,ih]=sizes[file],b=await fs.readFile(ROOT+'/'+file),[l,t,rw,rh]=rect;
    s.images.add({dataUrl:'data:image/png;base64,'+b.toString('base64'),contentType:'image/png',alt,fit:'contain',position:{left:x,top:y,width:w,height:h},crop:{left:l/iw,top:t/ih,right:(iw-l-rw)/iw,bottom:(ih-t-rh)/ih}});
  }
  let s;
  s=page('5. Té ngã chỉ chiếm khoảng 3% thời lượng',['cell08_colab_output.txt','cell08_analysis.md'],
    'Biểu đồ phóng riêng 0–4% tổng thời lượng để đọc rõ hai phần nhãn té. Phần ngoài mọi nhãn té không vẽ trong cột. Dùng hợp khoảng, evaluable ưu tiên khi overlap. Ignored-only đã loại phần giao với evaluable. Không dùng padding ±2 giây của evaluator. Train ngoài nhãn 21598,66s, eval360,16s, ignored-only295,88s. Val7128,36s/134,64s/112,80s. Tỷ số ngoài/allfall32,9228 và28,8084. Ngoài nhãn chưa được xác minh toàn bộ là ADL sạch.');
  chart(s,['Train','Val'],[{name:'Té dùng để chấm',values:[1.6184,1.8254],fill:RED},{name:'Té bị bỏ qua',values:[1.3295,1.5293],fill:GOLD}],{max:4,unit:'% tổng thời lượng',stacked:true,format:'0.00'});
  side(s,'Khoảng 97% ngoài nhãn té','Train: 97,05%\nVal: 96,65%\n\nThời gian ngoài nhãn nhiều gấp khoảng 33 lần toàn bộ nhãn té ở train.','Mô hình phải tìm sự kiện ngắn giữa một chuỗi sinh hoạt rất dài.','Trục dọc chỉ phóng 0–4%. Ngoài nhãn té chưa chắc là ADL sạch.');
  bottom(s,'Train có 6 phút té evaluable trong 6,18 giờ. Accuracy theo frame dễ gây hiểu nhầm.');

  s=page('6. Vị trí 3 thiếu nhiều nhãn có thể dùng để chấm',['cell02_colab_output.txt','cell08_colab_output.txt'],
    'Số event train theo vị trí. Evaluable89/81/16, ignored31/38/104. Tổng120/119/120 nên việc ghi nhận event gần cân bằng theo vị trí, còn tập nhãn chấm lệch rõ. 104/120=86,7% nhãn vị trí3 ignored. Không cộng quality_low và needs_review do có giao. Không suy ra bỏ vị trí3 hoặc gán ignored thành negative.');
  chart(s,['Vị trí 1','Vị trí 2','Vị trí 3'],[{name:'Dùng để chấm',values:[89,81,16],fill:RED},{name:'Bỏ qua khi chấm',values:[31,38,104],fill:GOLD}],{max:140,unit:'Số event train',stacked:true,format:'0'});
  side(s,'Lệch ở chất lượng nhãn','Tổng event gần bằng nhau: 120, 119 và 120.\n\nNhưng 86,7% event vị trí 3 thuộc nhóm ignored.','Điểm tổng sẽ phản ánh vị trí 1 và 2 nhiều hơn vị trí 3.','Ignored vẫn là nhãn té. Cần xử lý mask riêng.');
  bottom(s,'Sự mất cân bằng nằm ở số nhãn tin cậy, dù tổng số lần té theo vị trí khá đều.');

  s=page('7. Validation chưa chấm được khả năng ở vị trí 3',['cell08_colab_output.txt'],
    'Val: evaluable33/34/0, ignored7/6/39, tổng40/40/39. 39/39 D3 ignored. Đây là giới hạn kiểm chứng, không cho phép loại vị trí3 khỏi mô hình.');
  chart(s,['Vị trí 1','Vị trí 2','Vị trí 3'],[{name:'Dùng để chấm',values:[33,34,0],fill:RED},{name:'Bỏ qua khi chấm',values:[7,6,39],fill:GOLD}],{max:50,unit:'Số event val',stacked:true,format:'0'});
  side(s,'0 event evaluable ở vị trí 3','Cả 39 nhãn tại vị trí này đều bị bỏ qua khi chấm.\n\n67 nhãn evaluable của val chỉ thuộc vị trí 1 và 2.','Val F1 cao chưa đủ chứng minh mô hình hoạt động tốt ở cả ba vị trí.','Vẫn giữ dữ liệu vị trí 3 để phân tích. Không cân bằng lại val.');
  bottom(s,'Khi báo cáo kết quả, cần nói rõ phạm vi mà tập validation thực sự kiểm chứng.');

  s=page('8. Bốn loại té ít lệch hơn bài toán té và sinh hoạt',['cell08_colab_output.txt'],
    'Train: eval42/52/51/41, ignored48/38/38/49, tổng90/90/89/90. Valeval14/19/20/14, ignored16/11/10/15. Tổngval30/30/30/29. Tỷ lệ max/min evaluabletrain52/41≈1,27. Những số này là event, không phải thời lượng.');
  chart(s,['Chute01','Chute02','Chute03','Chute04'],[{name:'Dùng để chấm',values:[42,52,51,41],fill:RED},{name:'Bỏ qua khi chấm',values:[48,38,38,49],fill:GOLD}],{max:110,unit:'Số event train',stacked:true,format:'0'});
  side(s,'Tổng mỗi loại gần 90 event','Nhãn evaluable dao động 41–52 event mỗi loại.\n\nChênh lệch lớn nhất khoảng 1,27 lần.','Ưu tiên xử lý té hiếm giữa sinh hoạt dài trước khi tăng trọng số theo loại té.','Chute là loại té. Dataset 1–3 là vị trí ghi.');
  bottom(s,'Mất cân bằng thời gian nghiêm trọng hơn chênh lệch số event giữa bốn loại té.');

  s=page('9. Một event té thường chỉ kéo dài khoảng 2 giây',['cell02_colab_output.txt'],
    'Biểu đồ trung vị thời lượng nhãn. Evaluabletrainmedian1,82s,val2s. Ignoredtrain1,46,val2,04. Train evaluablep10=1,18,p90=2,92,min1,max5. Valp10=1,252,p90=2,848,min1,02,max4,4. Trung vị không mô tả mọi event. Cửa sổ2s dùng trongEDA không phải độ dài mô hình đã chốt.');
  chart(s,['Train','Val'],[{name:'Dùng để chấm',values:[1.82,2.00],fill:RED},{name:'Bỏ qua khi chấm',values:[1.46,2.04],fill:GOLD}],{max:2.6,unit:'Trung vị thời lượng (giây)',format:'0.00'});
  side(s,'Ngắn nhưng không cố định','80% nhãn evaluable train nằm khoảng 1,18–2,92 giây.\n\nEvent dài nhất đạt 5 giây.','Cần đủ bối cảnh trước và sau té, đồng thời dự đoán được biên bắt đầu và kết thúc.','Cửa sổ EDA 2 giây chỉ phục vụ so sánh thống kê.');
  bottom(s,'Một độ dài clip cố định chưa giải quyết được yêu cầu định vị event trong stream.');

  s=page('10. Dữ liệu qua được các kiểm tra kỹ thuật',['cell04_colab_output.txt','cell04_analysis.md'],
    'Đã quét đầy đủ CIR của18stream, giữ theochunk. Các tiêu chí trong bảng đều không phát hiện lỗi. Timestamp50Hz regular, maxgriderror2,273737e-13s. Frame toàn0không xuất hiện. Những kết quả này không xác minh toàn bộ nhãn hoặc loại mọi lỗi thu nhận.');
  table(s,[['Kiểm tra trên 18 stream','Kết quả'],['Đọc đủ frame và đúng schema','18/18 đạt'],['NaN / Inf và frame toàn số 0','Không phát hiện'],['Timestamp không tăng hoặc sai bước 50 Hz','Không phát hiện'],['Sai số lưới thời gian lớn nhất','2,27 × 10⁻¹³ giây']],170,[800,352],26,330);
  txt(s,'Có thể bắt đầu tiền xử lý và xây baseline.',70,538,1130,45,29,true);
  txt(s,'Tuy nhiên, file hợp lệ về kỹ thuật chưa bảo đảm nhãn chính xác hoặc tín hiệu không có artefact.',70,605,1120,66,26);

  s=page('11. Cùng một lần té, ba radar phản ứng rất khác nhau',['cell03_colab_output.txt','cell03_01_train_01_0055.png'],
    'Vẽ lại số thống kê gốc củatrain01_0055, vị trí1Chute03evaluable, GT631,22–632,78. Đại lượng là fall_rms_mean của residual EMA nhân10^4 để dễ đọc. EMAcausalτ1s với warmup3s. Không trộn với RMS sai phân ở phân tích sau. 29444/29171≈37,83 và29444/30722≈14,80. Một ví dụ không đại diện toàn tập.');
  chart(s,['29171','29444','30722'],[{name:'RMS trong nhãn té',values:[.1918,7.256,.4904],fill:BLUE}],{max:9,unit:'RMS residual EMA (×10⁻⁴ CIR)',format:'0.00'});
  side(s,'Radar 29444 nổi bật','RMS trung bình trong nhãn té khoảng 15 lần radar 30722 và 38 lần radar 29171.','Trung bình ba radar quá sớm có thể làm loãng tín hiệu mạnh ở một góc quan sát.','Ví dụ vị trí 1, dài 1,56 giây. RMS chưa phải điểm phát hiện hay SNR.');
  bottom(s,'Đây là lý do để khảo sát từng radar trước khi quyết định cách kết hợp.');

  s=page('12. Radar phản ứng mạnh thay đổi theo vị trí té',['cell07_colab_output.txt','cell07_analysis.md'],
    'MedianP95RMS adjacentdifference, evaluabletrainD1n89,D2n81,D3n16. D1[1,787e-5,5,534e-4,4,746e-5],D2[4,385e-5,9,599e-5,1,160e-3],D3[1,277e-4,3,036e-5,1,949e-5]. Nhân1e4. Nhóm có medianlớn nhấtkhácnhau. Không suy ra bestdetector. Không dùng label vị trí test để chọn radar.');
  chart(s,['Vị trí 1','Vị trí 2','Vị trí 3'],[{name:'29171',values:[.1787,.4385,1.277],fill:BLUE},{name:'29444',values:[5.534,.9599,.3036],fill:GOLD},{name:'30722',values:[.4746,11.60,.1949],fill:GREEN}],{max:14,unit:'Trung vị P95 sai phân RMS (×10⁻⁴)',format:'0.00',labels:false});
  side(s,'Không có một radar luôn mạnh nhất','Median lớn nhất:\nVị trí 1: radar 29444\nVị trí 2: radar 30722\nVị trí 3: radar 29171','Giữ đủ ba radar. Có cơ sở để thử kết hợp thích ứng theo tín hiệu.','Độ mạnh tín hiệu chưa chứng minh độ chính xác. Vị trí 3 chỉ có 16 event.');
  bottom(s,'Chưa có bằng chứng để chốt attention, max pooling hay averaging là cách tốt nhất.');

  s=page('13. Điểm nối ADL cũng có thể tạo biến thiên mạnh',['cell07_colab_output.txt'],
    'MedianP95RMSsai phân của cửa sổ2s. Trainn186eval,5224ADLinterior,1416junction. Giá trị29171[3,020e-5,1,601e-5,6,785e-5],29444[1,510e-4,4,695e-5,7,185e-5],30722[7,687e-5,2,478e-5,6,752e-5]. Nhân1e5. Tỷsốmedianfall/interior1,89/3,22/3,10. Đây khácmedianpairedjoin/control.');
  chart(s,['29171','29444','30722'],[{name:'Té evaluable',values:[3.020,15.10,7.687],fill:RED},{name:'ADL nội bộ',values:[1.601,4.695,2.478],fill:BLUE},{name:'ADL gần điểm nối',values:[6.785,7.185,6.752],fill:'#7859A1'}],{max:18,unit:'Trung vị P95 sai phân RMS (×10⁻⁵)',format:'0.0',labels:false});
  side(s,'Biến thiên lớn chưa đủ để gọi là té','Té có median cao hơn ADL nội bộ khoảng 1,9–3,2 lần.\n\nRiêng radar 29171, median gần điểm nối còn cao hơn té.','Negative khó cần có cả sinh hoạt chuyển động và các vùng chuyển tiếp.','Chỉ thống kê cửa sổ train đã chọn. Chưa đo false alarm của detector.');
  bottom(s,'Mô hình cần học cấu trúc tín hiệu theo thời gian, thay vì chỉ dựa vào một mức năng lượng.');

  s=page('14. Phân bố té và ADL vẫn giao nhau trên radar 29444',['cell07_window_distributions_original.png','cell07_colab_output.txt'],
    'Phóng riêng ô ECDFP95 của29444từảnhgốc, giữtrục/legend. ECDFy là tỷ lệcửasổcógiátrị≤x. Càngsangphải thườngbiếnthiêncànglớn. Trụcxsymlogtheonotebook, khôngđọcnhưlinear. Đỏeval, vàngignored,xanhADLinterior,tímjunction,xámbuffer. Fall/interiorratioofmedians3,22. Giao phân bốkhôngbằngprecisionrecall, selectionkhôngtoànbộnegativefullstream.');
  await crop(s,'cell07_window_distributions_original.png',[535,28,535,404],64,155,735,497,'Phóng riêng ECDF P95 RMS sai phân radar 29444, giữ trục và chú giải gốc');
  side(s,'Té thường lệch sang phải','Đỏ: té evaluable\nXanh: ADL nội bộ\nTím: ADL gần điểm nối\n\nMedian té cao hơn ADL nội bộ 3,22 lần.','Các đường vẫn chồng lấp. Một ngưỡng năng lượng chưa tách sạch hai nhóm.','ECDF là tỷ lệ mẫu ≤ giá trị trên trục x. Đây chưa phải ROC hay F1.');

  s=page('15. Radar 29171 cho thấy rõ rủi ro ở điểm nối',['cell07_window_distributions_original.png','cell07_colab_output.txt'],
    'Phóng riêng ô radar29171 ảnhgốc. Medianjunction6,785e-5vsevaluable3,020e-5≈2,25lần. ADLinterior1,601e-5. 1416junction,186eval. CácđườngECDFgiao nhau. Khôngkhẳngđịnhtoànbộjunctiondo crossfadehayngưỡng nào FPbao nhiêu.');
  await crop(s,'cell07_window_distributions_original.png',[0,28,535,404],64,155,735,497,'Phóng riêng ECDF P95 RMS sai phân radar 29171');
  side(s,'Điểm nối có thể mạnh hơn té','Tím: ADL gần điểm nối\nĐỏ: té evaluable\n\nMedian nhóm điểm nối cao gấp khoảng 2,25 lần nhóm té.','Tăng độ nhạy theo năng lượng có thể gặp nhiều vùng ADL khó. Cần kiểm tra lỗi trên full stream.','Nhận định về báo động giả là giả thuyết cần kiểm chứng bằng detector.');

  s=page('16. Khoảng một phần tư cặp frame liền nhau giống hệt',['cell05_colab_output.txt'],
    'Trainweightedrepeatpairpct26,325264/26,343957/26,223621%,ALL3=23,624859%. ALL3là mỗi radar giữ nguyên so với chính nó ở cùng cặp thời điểm. Khoảng99%repeat runs2frames. Mẫusốrepeatpairs khácnumberruns. ALL3maxspan1,22s,109runs≥0,5s khônglà109lỗiđộclập.');
  chart(s,['29171','29444','30722','Cả ba'],[{name:'Cặp giống hệt',values:[26.325264,26.343957,26.223621,23.624859],fill:BLUE}],{max:35,unit:'% cặp frame liền nhau trên train',format:'0.00'});
  side(s,'Hiện tượng có ở cả ba radar','Khoảng 26,3% cặp lặp trên từng radar.\n\n23,6% cặp cùng lặp ở cả ba. Phần lớn run lặp chỉ có hai frame.','Giữ nguyên timestamp. Xóa frame trùng sẽ làm thay đổi thời lượng và biên event.','Chưa xác định nguyên nhân là thu nhận, nội suy hay xử lý trước.');
  bottom(s,'Cặp frame giống nhau là một đặc tính quan sát được, chưa tự chứng minh mất gói.');

  s=page('17. Một đoạn CIR giữ nguyên dài đã được kiểm chứng',['cell06_01_long_repeat.png','cell06_colab_output.txt'],
    'Ảnh phóng ô raw/difference radar29171của train02runALL3dàinhất. [1355,40,1356,64),62frames,spanfirsttolast1,22s. ALL3đãverifyconstanttrêntấtcảradar,khôngphảichỉôđanghiện. Profilegiữtheotừngradar,khácnhaugiữaradars. TrongADLpha trà,nofall/join. Màutímkhoảngđượcaudit0–1,24s. Nhiều cặp lặp ngoài focus cũng xuất hiện.');
  txt(s,'CIR gốc, radar 29171',64,158,550,35,25,true);
  txt(s,'Sai phân giữa hai frame, radar 29171',660,158,556,35,25,true);
  await crop(s,'cell06_01_long_repeat.png',[20,56,470,190],64,205,550,255,'CIR gốc radar 29171 của run dài được kiểm chứng');
  await crop(s,'cell06_01_long_repeat.png',[1015,56,460,190],660,205,556,255,'Sai phân radar 29171 bằng 0 trong khoảng run tím');
  txt(s,'62 frame liên tiếp giữ nguyên ở cả ba radar',70,494,1130,45,29,true);
  txt(s,'Vùng tím bắt đầu tại 0 giây và phủ 1,24 giây. Đoạn này nằm trong hoạt động pha trà, không chạm nhãn té hay điểm nối đang xét.',70,548,1130,75,26);
  txt(s,'Ta xác nhận CIR giữ nguyên. Người đứng yên hay mất gói vẫn chỉ là các khả năng chưa kiểm chứng.',70,635,1130,42,23);

  s=page('18. Gần điểm nối, mức biến thiên tăng so với lân cận',['cell05_colab_output.txt','cell06_colab_output.txt','C:/workspace/project/ABC2027/data/scripts/build_streams.py'],
    'Median1745joins,1645validlocalpairedcomparisonsperradar. MedianratioP95near/localcontrol4,317396/1,376304/1,828400. Mỗi tỷ số so quanh cùng điểm nối với đối chứng lân cận, khácratioofgroupmedians. Streamgeneratorcrossfade0,2s. Cóbiếnthiênmạnhchưađobáođộnggiảhaycausality.');
  chart(s,['29171','29444','30722'],[{name:'Gần nối / đối chứng',values:[4.317396,1.376304,1.828400],fill:'#7859A1'}],{max:5.5,unit:'Trung vị tỷ số ghép cặp (lần)',format:'0.00'});
  side(s,'Radar 29171 nhạy với vùng nối','Median tỷ số đạt 4,32 lần.\n\nMỗi radar có 1.645 so sánh cục bộ hợp lệ trên train.','Các vùng chuyển tiếp là nơi cần kiểm tra kỹ khi phân tích false alarm của baseline.','Thống kê mô tả. Chưa tách hết ảnh hưởng hoạt động và phép ghép.');
  bottom(s,'So sánh cục bộ củng cố quan sát về điểm nối, nhưng chưa xác định nguyên nhân duy nhất.');

  s=page('19. Ví dụ chuyển từ đọc sách sang đánh răng',['cell06_02_junction_29171.png','cell06_colab_output.txt'],
    'train06join1162,62–1162,82;anchorstart. Chọn theoq90của29171,khôngđạidiệntoànbộjoins. Ratios6,646091/1,6416/3,4969. 30nearframes100control. Ảnhphóngradar29171signedadjacentdifference, thangmàugốc. Vùngcamgầnjoin,xanhlàcontrol. Khôngcófalllabeltrongcửasổ.');
  await crop(s,'cell06_02_junction_29171.png',[1015,56,460,190],64,186,740,340,'Radar 29171, sai phân quanh điểm nối đọc sách sang đánh răng');
  txt(s,'Trục ngang: giây so với đầu điểm nối.\nCam nhạt: gần nối. Xanh nhạt: đối chứng.\nSai phân CIR: đỏ dương, xanh âm.',75,550,720,110,24);
  side(s,'Có biến thiên rõ dù không có nhãn té','Khoảng ghép dài 0,20 giây.\n\nP95 RMS sai phân gần nối / đối chứng của radar 29171 đạt 6,65 lần.','Vùng nối tạo một ví dụ ADL khó cho mô hình chỉ nhìn mức biến thiên.','Ví dụ chọn ở khoảng phân vị 90% của tỷ số, không đại diện tất cả điểm nối.');

  s=page('20. Tỷ lệ frame lặp khác nhau giữa các nhóm cửa sổ',['cell07_colab_output.txt'],
    'Medianexactrepeatpairpcttừngradarởcácnhómđều28,28ADLinterior,26,26junction,18,18eval,14,14ignored. 2s100frames,99internalpairs. Medianroundedtừoutput; cóchồnglấpphânbố. Motion/source/acquisitioncausesnotestablished. Notfeatureperformance.');
  chart(s,['ADL nội bộ','ADL gần nối','Té chấm','Té ignored'],[{name:'Cặp frame giống hệt',values:[28.28,26.26,18.18,14.14],fill:BLUE}],{max:35,unit:'Trung vị % cặp lặp trong cửa sổ 2 giây',format:'0.00'});
  side(s,'Nhóm té thường lặp ít hơn','ADL nội bộ: 28,28%\nTé evaluable: 18,18%\n\nChênh lệch 10,1 điểm phần trăm ở median.','Cần kiểm tra mô hình có dựa quá nhiều vào dấu vết lặp hoặc nguồn ghi hay không.','Có thể liên quan chuyển động hoặc xử lý dữ liệu. Chưa kết luận quan hệ nhân quả.');
  bottom(s,'Đây là một cảnh báo về shortcut có thể xảy ra, chưa phải đặc trưng đã chứng minh hiệu quả.');

  s=page('21. Nhóm ignored khác cả vị trí lẫn bối cảnh',['cell07_colab_output.txt','cell07_analysis.md'],
    'D3ratio104/173=60,1%ignoredvs16/186=8,6%eval. Mediancoverage.91vs.73. D1radar29444ignoredmedian6,805e-4vseval5,534e-4≈23%cao hơn. D3radar29171eval1,277e-4/ignored3,657e-5≈3,49. Khôngcoiignorednegative,khôngquychấtlượnglànguyênnhânduynhất.');
  table(s,[['Đặc điểm trên train','Evaluable','Ignored'],['Số event','186','173'],['Tỷ trọng vị trí 3 trong nhóm','8,6%','60,1%'],['Trung vị phần cửa sổ 2 giây thuộc nhãn té','91%','73%']],175,[650,251,251],26,265);
  txt(s,'Ignored không đồng nghĩa tín hiệu yếu hơn.',70,485,1120,44,29,true);
  txt(s,'Ở vị trí 1, radar 29444 có median ignored cao hơn evaluable khoảng 23%. Vị trí, độ dài nhãn và context cùng thay đổi.',70,544,1120,80,26);
  txt(s,'Vì vậy, chưa thể giải thích mọi khác biệt chỉ bằng cờ chất lượng.',70,637,1130,35,25,true);

  function parseCSV(text) {
    const rows=[];let row=[],v='',quoted=false;
    for(let i=0;i<text.length;i++) {const c=text[i];if(c==='"'){if(quoted&&text[i+1]==='"'){v+='"';i++;}else quoted=!quoted;}else if(c===','&&!quoted){row.push(v);v='';}else if((c==='\n'||c==='\r')&&!quoted){if(c==='\r'&&text[i+1]==='\n')i++;row.push(v);if(row.some(Boolean))rows.push(row);row=[];v='';}else v+=c;}if(v||row.length){row.push(v);rows.push(row);}const heads=rows.shift();return rows.map(r=>Object.fromEntries(heads.map((h,i)=>[h,r[i]])));
  }
  const events=parseCSV(await fs.readFile('C:/workspace/project/ABC2027/data/streams_events.csv','utf8'));
  const frames={train_00:88117,train_01:88147,train_02:85923,train_03:88085,train_04:88243,train_05:88327,train_06:88356,train_07:88311,train_08:88371,train_09:88103,train_10:88014,train_11:87941,train_12:56797,val_00:88189,val_01:88421,val_02:88084,val_03:88526,val_04:15570};
  function timeline(s,split) {
    const ids=Object.keys(frames).filter(id=>id.startsWith(split)),segs=ids.map(id=>{
      const ee=events.filter(e=>e.stream_id===id).map(e=>({...e,a:+e.t_start,b:+e.t_end,ig:e.ignore==='true'||e.quality==='low'||e.needs_review==='true'}));
      const bounds=[...new Set([0,frames[id]/50,...ee.flatMap(e=>[e.a,e.b])])].sort((a,b)=>a-b);
      return bounds.slice(0,-1).map((a,i)=>{const b=bounds[i+1],over=ee.filter(e=>e.a<b&&e.b>a),g=over.some(e=>!e.ig)?'eval':over.length?'ignore':'outside';return {len:(b-a)/60,g};});
    });
    const maxN=Math.max(...segs.map(a=>a.length));
    const series=Array.from({length:maxN},(_,i)=>({name:String(i),values:segs.map(a=>a[i]?.len||0),fill:GRAY,points:segs.map((a,idx)=>({idx,fill:a[i]?.g==='eval'?RED:a[i]?.g==='ignore'?GOLD:GRAY,line:{style:'solid',fill:'none',width:0}})),line:{style:'solid',fill:'none',width:0}}));
    const ch=chart(s,ids,series,{max:30,unit:'Phút tính từ đầu mỗi stream',horizontal:true,stacked:true,labels:false,format:'0',full:true});
    ch.hasLegend=false;ch.barOptions.gapWidth=split==='train'?35:60;ch.yAxis.majorUnit=5;
    txt(s,'Đỏ: té evaluable. Vàng: té ignored. Xám: ngoài mọi nhãn té.',75,586,1110,34,23);
  }
  s=page('22. Validation cần giữ nguyên thời lượng stream',['cell08_colab_output.txt','cell08_fall_timeline_original.png','C:/workspace/project/ABC2027/data/streams_events.csv','cell04_colab_output.txt'],
    'Timeline dựng lại native từ metadataeventvàT/50theoaudit. Intervalwidthtrue,noexaggeration. Evaluableprioritizedforoverlap. Val04=15570/50/60=5,19phút. Valother29,4–29,5phút. Whitespaceafterendnotbackground. Khôngpaddingignorecủaevaluator.');
  timeline(s,'val');bottom(s,'Val_04 chỉ dài 5,19 phút. Vùng trắng sau thanh không phải background để tính FA/h.');

  s=page('23. Các nhãn té rất mỏng trên chuỗi train dài',['cell08_fall_timeline_original.png','C:/workspace/project/ABC2027/data/streams_events.csv','cell04_colab_output.txt'],
    'Nativeintervaltimelineall13train. Train12=56797/50/60=18,9323phút. Tấtcả18streambắtđầu0riêngbiệt, syntheticconcatenation. Mầufallwidthtrue~2s/30min. Khôngsuyraindependenceormotionnaturality.');
  timeline(s,'train');bottom(s,'Event khoảng 2 giây rất ngắn so với stream gần 30 phút. Đánh giá phải chạy full stream.');

  s=page('24. Nhiều cửa sổ không đồng nghĩa nhiều lần ghi độc lập',['cell07_colab_output.txt','cell07_analysis.md'],
    '5224ADLinteriorwindows90sourcepaths. Topcounts240/198/188/187/178. Faire_pates5present13streams. Pathreusealone≠sameframesortrainvalleak. SourcebalancedADLmedians1,618e-5/4,889e-5/2,715e-5nearwindowweighted. Sourcebalancedjunctiondrops1117/1416multisource,notcomparablecohort. Crosssplitpath+intervalauditpending.');
  table(s,[['File nguồn ADL','Số cửa sổ 2 giây'],['Faire_pates_5.json','240'],['Faire_pates_4.json','198'],['Faire_pates_12.json','188'],['Faire_pates_9.json','187'],['Faire_pates_6.json','178']],165,[800,352],26,310);
  txt(s,'5.224 cửa sổ ADL nội bộ chỉ đến từ 90 file nguồn.',70,509,1130,45,29,true);
  txt(s,'Cùng một đường dẫn xuất hiện lại chưa chứng minh trùng frame hay rò rỉ train–val. Cần đối chiếu cả khoảng thời gian gốc.',70,572,1120,83,26);

  s=page('25. Giới hạn của những kết luận hiện tại',['cell07_analysis.md','C:/workspace/project/ABC2027/data/README.md'],
    'READMEcảnhbáobiênnhãn±0,5–1s,contextprefallshortcut. ĐâylàthôngtintàiliệuchứkhôngphảiestimateEDA. Chưa auditcrosssplitnguồn+interval. Khôngthựcnghiệmmôhìnhchưa cóF1. Bấtđịnhchỉmetricquantrọng.');
  table(s,[['Giới hạn','Điều chưa thể khẳng định'],['Stream ghép và bối cảnh vị trí cố định','Khả năng triển khai trên dữ liệu đời thực'],['Chưa đối chiếu nguồn train–val theo interval','Mức độc lập giữa hai tập'],['Val không có evaluable tại vị trí 3','Hiệu quả phát hiện ở đủ ba vị trí'],['Biên nhãn có bất định khoảng ±0,5–1 giây','Mốc nhãn là thời điểm tuyệt đối chính xác'],['EDA chưa huấn luyện detector','F1 hoặc tỷ lệ báo động giả đạt được']],166,[575,577],25,375);
  bottom(s,'Kết quả hiện tại mô tả dữ liệu và chỉ ra rủi ro. Hiệu quả mô hình cần thí nghiệm riêng.');

  s=page('26. Kết luận EDA và hướng triển khai',['cell08_analysis.md','cell07_analysis.md','C:/workspace/project/ABC2027/data/src/abc2027/evaluate.py'],
    'Hướngtriểnkhaichưađượctest. OfficialmeanF1tIoU.1/.3/.5,tiebreakmedianabsstart@.3thenFA/h@.3. Keepnaturalval,ignoredmaskcompatible,no testcompositionfeatures. Goalchallengescorefirst.');
  table(s,[['Từ kết quả EDA','Hướng xử lý tiếp theo'],['Té hiếm và chỉ kéo dài vài giây','Sampling trên train, học định vị đầu và cuối'],['Radar mạnh thay đổi theo vị trí','Giữ ba radar, so sánh các cách kết hợp'],['ADL và vùng nối có thể biến thiên mạnh','Giữ negative khó, phân tích false alarm'],['Ignored và nguồn ghi gây lệch nhóm','Mask rõ ràng, audit nguồn trước baseline']],170,[570,582],26,308);
  txt(s,'Bước gần nhất: kiểm tra overlap nguồn train–val, rồi chạy baseline.',70,516,1120,66,28,true);
  txt(s,'Chấm trên full stream bằng mean event F1 tại tIoU 0,1 / 0,3 / 0,5. Giữ nguyên phân bố validation.',70,603,1120,70,26);

  s=page('Phụ lục A. Đỉnh mạnh có thể nằm ngoài nhãn té ignored',['cell03_colab_output.txt','cell03_04_train_05_0105.png'],
    'Train05_0105D3lowqualityChute04,GT1123,62–1124,94. EMAresidualRMSpeakwindow[2,083e-4,4,275e-4,2,282e-3],fall[1,163e-4,4,716e-5,1,115e-4]. Scale1e4. Peakwindow30722/fallpeak≈20,47. Cùngwindowcho2seriesnhưngwindowinclfall, không độc lập. Khôngkếtluậnnhãnsai.');
  chart(s,['29171','29444','30722'],[{name:'Đỉnh toàn cửa sổ',values:[2.083,4.275,22.82],fill:BLUE},{name:'Đỉnh trong nhãn té',values:[1.163,.4716,1.115],fill:RED}],{max:28,unit:'Đỉnh RMS residual EMA (×10⁻⁴)',format:'0.00',labels:false});
  side(s,'Radar 30722 có đỉnh ngoài nhãn','Đỉnh toàn cửa sổ cao gấp khoảng 20,5 lần đỉnh trong nhãn té.','Cửa sổ chứa té có thể có chuyển động khác mạnh hơn. Cần giữ thông tin thời gian và mask.','Một ví dụ low quality. Chưa đủ bằng chứng kết luận nhãn sai.');
  bottom(s,'Không thể gán nhãn té cho mọi đỉnh năng lượng mạnh trong cửa sổ chứa event.');

  s=page('Phụ lục B. Hoạt động đi bộ cũng tạo tín hiệu mạnh',['cell03_colab_output.txt','cell03_05_train_03_0091.png'],
    'ADLMarchertrain03_0091,window1366,46–1374,46. EMApeak[1,417e-4,1,335e-3,1,542e-4]. Scale1e4. Đểso ví dụD1fall29444peak1,594e-3,ADL1,335e-3≈84%, chỉminhhoạkhôngsuyraclassifiermetrics.');
  chart(s,['29171','29444','30722'],[{name:'Đỉnh RMS khi đi bộ',values:[1.417,13.35,1.542],fill:BLUE}],{max:17,unit:'Đỉnh RMS residual EMA (×10⁻⁴)',format:'0.00'});
  side(s,'ADL không phải lúc nào cũng yên','Radar 29444 đạt đỉnh 1,335 × 10⁻³ CIR trong ví dụ đi bộ này.','Negative huấn luyện cần có hoạt động thật sự chuyển động, thay vì chủ yếu là nền tĩnh.','Một ví dụ train. Chưa ước tính độ khó của toàn bộ ADL từ trường hợp này.');
  bottom(s,'Mức tín hiệu cao xuất hiện ở cả té và sinh hoạt. Cách diễn biến theo thời gian mới cần kiểm tra tiếp.');

  s=page('Phụ lục C. Chuyển động có thể xuất hiện trước điểm nối',['cell06_03_junction_30722.png','cell06_colab_output.txt'],
    'train11selectedjoin462,98–463,18. Radar30722q90ratio4,993072,294447,8448,291711,1440. Jointrước461,82–462,02. Chỉrightcontrol50framesvà29near. Phóngradar30722differenceôhàng3. Timelinewashhands→shortcleanup→pasta. Movementbeforeselectedjoin, khôngcausallyallcrossfade.');
  await crop(s,'cell06_03_junction_30722.png',[1015,440,460,197],64,190,740,330,'Sai phân radar 30722 của ví dụ có hai điểm nối gần nhau, giữ trục gốc');
  txt(s,'Trục ngang: giây so với đầu điểm nối đang xét.\nSai phân CIR: đỏ dương, xanh âm.',75,550,720,100,24);
  side(s,'Hai điểm nối gần nhau','Tại 462,98–463,18 giây, tỷ số gần nối / đối chứng của radar 30722 đạt 4,99 lần.\n\nChỉ còn đối chứng hợp lệ bên phải.','Khó tách ảnh hưởng hoạt động khỏi phép ghép. Cần đọc cả bối cảnh quanh điểm nối.','Ví dụ chọn có chủ đích, không dùng để ước tính tỷ lệ lỗi toàn tập.');
  return {slideCount:presentation.slides.items.length,nativeCharts:presentation.slides.items.reduce((a,s)=>a+s.charts.items.length,0)};
}
