import fs from 'node:fs/promises';
import {defineLayoutSlot,fillLayoutSlot,addSlideNumber} from '/home/haduckien/.codex/plugins/cache/openai-primary-runtime/presentations/26.1209.12334/skills/presentations/container_tools/native_layout_slots.mjs';
import {makeSpeakerNotesParagraphs} from '/home/haduckien/.codex/plugins/cache/openai-primary-runtime/presentations/26.1209.12334/skills/presentations/container_tools/artifact_tool_utils.mjs';
export const ROOT="/media/haduckien/E/Studying/HK7/Speech_Processing/CK/bai4/nhi/outputs/slides_e5a_forward";
const D=JSON.parse(await fs.readFile(ROOT+'/observations.json','utf8'));
D.source_root="/media/haduckien/E/Studying/HK7/Speech_Processing/CK";
const images={};
for(const name of ["alpha_real", "augment_real", "cmn_real", "confusion", "em_actual", "map_real", "mfcc_real", "paths_0", "paths_3", "pca", "scores_real", "speaker_eta", "state_em_ref", "test_examples", "test_feature_shift", "test_shift", "train_duration", "train_noise", "vad_real", "warp_real"]){
 const b=await fs.readFile(ROOT+'/assets/'+name+'.png');
 images[name]=b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
}
const N='#173541',T='#00857F',O='#D8752C',B='#3678B5',R='#B6443F',G='#48606B',L='#E4F1ED',W='#FAFAF7';
const FONT='Inter';
function tx(s,name,value,x,y,w,h,size=19,color=N,bold=false,align='left'){let sh=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});sh.text=value;sh.text.style={typeface:FONT,fontSize:size+'pt',color,bold,alignment:align,insets:0,verticalAlignment:'top'};return sh;}
function rect(s,name,x,y,w,h,fill=L){return s.shapes.add({name,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});}
function node(s,value,x,y,w=220,h=98,color=L){let sh=rect(s,'Module '+value,x,y,w,h,color);sh.text=value;sh.text.style={typeface:FONT,fontSize:'17pt',color:N,bold:true,alignment:'center',verticalAlignment:'middle',insets:10};return sh;}
function arrow(s,a,b,from='right',to='left'){s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{style:'solid',fill:N,width:1.6},tail:{type:'triangle',width:'sm',length:'sm'}});}
function flow(s,labels,x=65,y=230,width=1150,h=105){let gap=28,w=(width-gap*(labels.length-1))/labels.length;let nodes=labels.map((v,i)=>node(s,v,x+i*(w+gap),y,w,h));for(let i=1;i<nodes.length;i++)arrow(s,nodes[i-1],nodes[i]);return nodes;}
function takeaway(s,value){rect(s,'Takeaway background',60,607,1160,68);tx(s,'Takeaway',value,78,618,1122,54,17.5,N,true);}
function points(s,items,x=900,y=205,w=310,gap=113,size=18){items.forEach((v,i)=>tx(s,'Body '+i,v,x,y+i*gap,w,gap-12,size));}
function head(s,value,x,y,w=310){tx(s,'Panel heading',value,x,y,w,36,20,T,true);}
function img(s,name,x=60,y=195,w=800,h=380){s.images.add({blob:images[name],contentType:'image/png',fit:'contain',position:{left:x,top:y,width:w,height:h},alt:name});}
function table(s,values,x=60,y=200,w=1160,h=330,widths){let tb=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values:values.map(r=>r.map(String)),...(widths?{columnWidths:widths}:{})});tb.borders.assign({style:'solid',fill:'#D5DDDA',width:.6});for(let i=0;i<values.length;i++)for(let j=0;j<values[0].length;j++){let c=tb.getCell(i,j);c.fill=i===0?N:(i%2?W:'#F0F4F1');c.text.style={typeface:FONT,fontSize:'17pt',color:i===0?'#FFFFFF':N,bold:i===0,alignment:j===0?'left':'center',insets:8};}return tb;}
function chart(s,type,cats,series,x=60,y=205,w=800,h=375,options={}){return s.charts.add(type,{position:{left:x,top:y,width:w,height:h},categories:cats,series,hasLegend:series.length>1,legend:{position:'bottom',textStyle:{typeface:FONT,fontSize:'12pt'}},chartFill:'none',plotAreaFill:'none',xAxis:{textStyle:{typeface:FONT,fontSize:'12pt',color:G},majorGridlines:null},yAxis:{textStyle:{typeface:FONT,fontSize:'12pt',color:G},majorGridlines:{style:'solid',fill:'#DCE4E0',width:.6}},...options});}
function notes(s,cues,sources=[]){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});}
const guides=JSON.parse(await fs.readFile('/tmp/e5a_forward/narration.json','utf8'));
const metric=Object.fromEntries(D.cv.outer.map(row=>[row.stage,row]));
const folds=['AFGN','BHIO','CLJQ','DPKR','ETMS'];
const valid=D.cv.refit_selection;
const show=(v,d=2)=>Number(v).toFixed(d).replace('.',',');
const testPath=D.source_root+'/bai4/nhi/outputs/si_v14_vtln/test/';
const srcPath=D.source_root+'/bai4/nhi/outputs/si_v14_vtln/';
function ranks(file){
 const r=D.predictions.find(row=>row.file===file);
 return r.top5_ids.split(' ').map(i=>D.labels[Number(i)]);
}
const H={
1:["Nhận dạng từ rời rạc với E5a", "Bài 4 · MFCC 39 chiều, GMM–HMM và Forward"],
2:['Từ đặc trưng phổ đến mô hình chuỗi','Bài 4 kế thừa MFCC, đồng thời giữ thứ tự thời gian của toàn từ'],
3:["Đánh giá theo người nói", "20 người huấn luyện A–T và 5 người kiểm thử U/V/X/Y/Z"],
4:['EDA train: phần im lặng dài hơn vùng tiếng nói','Thống kê theo frontend thực tế dùng cho E5'],
5:['EDA train: độ to và nền nhiễu khác nhau giữa người nói','Cần chuẩn hóa tín hiệu, nhưng không suy ra rằng mọi WAV đều cần khử nhiễu'],
6:['EDA train: từ đơn chồng lấn khi nén còn hai chiều','Ví dụ sáu từ, mỗi từ gồm 20 WAV của 20 người nói'],
7:["Đặc trưng MFCC thay đổi theo từ và người nói", "Phân tích phương sai trên dữ liệu huấn luyện"],
8:["VAD giữ vùng phát âm trước khi tính MFCC", "Dạng sóng và biên cắt thực của A03.wav, từ Vào"],
9:["MFCC 39 chiều biểu diễn phổ và biến thiên", "Ba nhóm hệ số trích từ A03.wav sau VAD"],
10:['Baseline V10 là lõi nhận dạng mà E5 kế thừa','Một bộ 52 GMM–HMM, số state thay đổi theo từng từ'],
11:['State biểu diễn tiến trình thời gian trong từ','Tự lặp hoặc tiến một state, khởi đầu tại state 1'],
12:["GMM đường chéo giảm số tham số", "Mỗi Gaussian có 78 tham số trung bình và phương sai với MFCC 39 chiều"],
13:['EM luân phiên ước lượng state và cập nhật tham số','Khởi tạo theo thời gian rồi tối ưu likelihood của các WAV train'],
14:["Các Gaussian dịch chuyển qua các vòng EM", "Thí nghiệm trên từ Một với 16 người, 7 trạng thái và 1 Gaussian mỗi trạng thái"],
15:['EM gần ổn định sau khoảng 20 vòng','Log-likelihood thực của 52 HMM ở lần refit toàn bộ train'],
16:["Chọn nStates và nMixes cho baseline V10", "Khảo sát trên 5 fold gốc, cố định MFCC 39 chiều"],
17:["E5a đạt 88,46% trong kiểm định lồng nhau", "V10, E4 và E5a được đánh giá trên cùng 5 fold ngoài cân bằng F0"],
18:["Pipeline E5a của Nhi", "Hai bộ GMM–HMM chấm điểm Forward trên cùng một WAV"],
19:["Weighted CMN trừ một phần độ lệch cepstrum", "Hệ số C1–C12 trước và sau chuẩn hóa trên A03.wav"],
20:["Tăng cường dữ liệu bằng tốc độ và nhiễu", "Các bản MFCC của A03.wav trong cache huấn luyện E5a"],
21:["SAT và MAP bù độ lệch MFCC", "Hai thành phần của phân bố bias đã học trong nhánh MFCC thường"],
22:["VTLN đổi cách lấy năng lượng theo dải Mel", "Phổ log-Mel thực của A03.wav qua hai bộ lọc"],
23:["Chọn alpha bằng điểm Forward có phạt", "Điểm của 13 ứng viên trên A03.wav theo cùng công thức khi nhận dạng"],
24:["Hợp điểm Forward của hai nhánh", "Điểm thực của nhãn Ngừng trên X10.wav"],
25:["Forward xếp hạng 52 từ", "Điểm E5a đã lưu của X09.wav, nhãn đúng Dừng"],
26:["Gói E5a dùng để kiểm thử", "Chọn trọng số trên 5 fold cân bằng rồi huấn luyện lại trên đủ 20 người"],
27:["Mức cải thiện của hợp điểm theo từng fold", "E4 là đối chứng w = 0, E5a chọn w ở vòng trong của từng fold"],
28:["E5a Forward đạt 71,15% Top-1 trên test", "185 WAV nhận dạng đúng trong 260 WAV thuộc 5 người nói mới"],
29:["Cách đọc Top-1, Top-3 và Top-5", "Mỗi WAV có 52 nhãn xếp theo điểm, từ cao xuống thấp"],
30:["Độ chính xác theo từng người nói", "Mỗi người có 52 WAV và được chấm bằng cùng checkpoint"],
31:["Ma trận nhầm lẫn 52 × 52 trên test", "Hàng là nhãn thật, cột là nhãn dự đoán Top-1"],
32:["Thứ hạng nhãn thật trong 75 WAV nhận sai", "55 mẫu xếp nhãn thật ở hạng 2 hoặc 3"],
33:["Khác biệt âm học giữa train và test", "Mức tín hiệu, thời lượng và khoảng cách đến mẫu cùng từ"],
34:["E5a giảm 16,44 điểm phần trăm từ CV đến test", "Cấu hình cố định đạt 87,60% trên 5 fold gốc và 71,15% trên test"],
35:["Đường trạng thái của ba WAV test", "Forward chọn nhãn, Viterbi truy vết từng nhánh của nhãn đã chọn"],
36:["Đường trạng thái của hai WAV còn lại", "Năm WAV rút ngẫu nhiên từ 260 mẫu, seed 42, không hoàn lại"],
37:["Kết quả nhận dạng từ trên người nói mới", "E5a Forward · MFCC 39, R3, hai Gaussian mỗi trạng thái, w = 0,50"]};
export async function build({presentation,input}){
 presentation.theme.defaultFont=FONT;
 if(input.reset){for(let s of [...presentation.slides.items])presentation.delete(s.toSnapshot().aid);}
 let ly=presentation.layouts.items.find(x=>x.name==='E5a Forward body');
 if(!ly){let master=presentation.masters.add('E5 reference body');ly=presentation.layouts.add('E5a Forward body');ly.setParentLayoutId(master.id);defineLayoutSlot(ly,{name:'Title',type:'title',index:0,position:{left:60,top:43,width:1160,height:65},style:{typeface:FONT,fontSize:'31pt',color:N,bold:true,insets:0}});defineLayoutSlot(ly,{name:'Subtitle',type:'subtitle',index:1,position:{left:62,top:118,width:1150,height:48},style:{typeface:FONT,fontSize:'17pt',color:G,insets:0}});defineLayoutSlot(ly,{name:'Source',type:'body',index:2,position:{left:62,top:690,width:1090,height:19},style:{typeface:FONT,fontSize:'9pt',color:G,insets:0}});addSlideNumber(master,{position:{left:1190,top:687,width:36,height:23},style:{typeface:FONT,fontSize:'11pt',color:T,alignment:'right',insets:0}});}
 for(let n=input.start;n<=input.end;n++){
 let s=presentation.slides.add({layoutId:ly.id});s.background.fill=W;
 for(let [name,value] of [['Title',H[n][0]],['Subtitle',H[n][1]],['Source',guides[n].source]])fillLayoutSlot(s,ly.placeholders.getAll().find(x=>x.name===name),value);
 switch(n){
 case 1:{tx(s,'Section','XỬ LÝ TIẾNG NÓI',63,205,900,40,18,T,true);
tx(s,'Cover subject','Từ V10 đến E5a',60,270,1130,130,53,N,true);
tx(s,'Cover scope','Nhận dạng độc lập từng WAV\nĐánh giá trên người nói chưa xuất hiện khi huấn luyện',65,417,1120,95,25,G);break;}
 case 2:table(s,[['Thành phần','BT1: FFT','BT2: MFCC + K-means','Bài 4: E5a'],['Đơn vị nhận dạng','Nguyên âm','Nguyên âm','52 từ rời rạc'],['Biểu diễn','Vector phổ','MFCC theo frame','Chuỗi T × 39'],['Đại diện lớp','Một vector trung bình','Nhiều tâm','S state × 2 Gaussian'],['So khớp','Khoảng cách Euclid','Tâm gần nhất','Điểm Forward']],60,218,1160,320,[260,270,310,320]);takeaway(s,'Một từ cần cả nội dung phổ và thứ tự diễn tiến của các đoạn âm');notes(s,['Không đưa accuracy của các bài khác lên cùng trục để xếp hạng vì số lớp và tập test khác nhau. HMM thêm cấu trúc thời gian mà vector trung bình bỏ đi.'],['/home/haduckien/Downloads/Speech Processing (3).pdf, trang 1']);break;
 case 3:{flow(s,['20 người train\n1.040 WAV','5 fold ngoài\n16 fit / 4 đánh giá','Huấn luyện lại\n20 người','Test người mới\n260 WAV'],65,218,1150,110);
table(s,[['Phân hoạch','Vai trò'],['5 fold gốc','Khảo sát cấu hình V10 và đối chiếu E5a cố định'],['5 fold cân bằng F0','Nested CV, 4 fold trong để chọn tham số'],['Tập test riêng','Chấm từng WAV, lấy nhãn thật từ tên tệp sau dự đoán']],65,382,1150,207,[335,815]);
takeaway(s,'Mỗi WAV ngoài fold được chấm bởi mô hình chưa học từ người nói đó');break;}
 case 4:img(s,'train_duration',60,190,810,390);head(s,'Thống kê train',910,205);points(s,['Trung vị toàn WAV: 1,699 s','Trung vị vùng nói: 0,445 s','Khoảng lặng làm chuỗi dài hơn nhưng không cung cấp đủ thông tin từ'],910,257,300,97);takeaway(s,'VAD tập trung mô hình vào vùng phát âm, cần giữ biên để tránh mất phụ âm yếu');notes(s,['Thống kê từ acoustic_files.csv với production frontend của checkpoint. Không dùng các định nghĩa vùng nói khác trong slide gốc để tạo một con số chung.'],[D.source_root+'/bai4/eda_test_outputs/acoustic_files.csv']);break;
 case 5:img(s,'train_noise',60,192,810,385);head(s,'Hệ quả cho thiết kế',910,205);points(s,['RMS trung vị −27,36 dBFS','Chuẩn hóa đỉnh xử lý khác biệt biên độ','Thêm nhiễu 20 dB ở train là augmentation, không phải khử nhiễu test'],910,258,300,99);takeaway(s,'Độ tương phản năng lượng là chỉ báo mô tả điều kiện thu âm');notes(s,['SNR proxy trong EDA là chênh lệch percentile năng lượng frame. Không đưa 34,3 dB trong bản mẫu vào cùng phép đo với 44,12 dB của EDA hiện tại nếu chưa đồng nhất định nghĩa.'],[D.source_root+'/bai4/eda_test_outputs/analysis_summary.json']);break;
 case 6:img(s,'pca',60,190,820,395);head(s,'Giới hạn phép chiếu',910,205);points(s,['PCA fit trên 1.040 WAV train','PC1 + PC2 giữ 17,18% phương sai','Sáu lớp vẫn có vùng chồng lấn','Bộ nhận dạng dùng đủ 39 chiều và chuỗi frame'],910,253,300,83);takeaway(s,'Phép chiếu giữ 17,18% phương sai. Mô hình dùng cả chuỗi MFCC 39 chiều');notes(s,['Mỗi điểm là vector MFCC trung bình của một WAV sau weighted CMN. PCA dùng train, không dùng test. Chọn sáu từ cố định để đọc được tên lớp, không chọn theo kết quả test.'],[ROOT+'/analysis/deck_data.json']);break;
 case 7:{img(s,'speaker_eta',60,188,820,395);
head(s,'Quan sát trên train',910,202);
points(s,['Biểu đồ so phần phương sai gắn với từ và với người nói','Ảnh hưởng của người nói khác nhau giữa các hệ số','CMN và VTLN xử lý hai dạng biến thiên khác nhau'],910,255,300,106);
takeaway(s,'EDA định hướng bước chuẩn hóa, hiệu quả nhận dạng được đo bằng CV theo người nói');break;}
 case 8:{img(s,'vad_real',60,195,825,382);
head(s,'Tiền xử lý',910,200);
points(s,['Trừ DC và ước lượng nền ở hai đầu WAV','VAD dùng ngưỡng bật +12 dB, tắt +7 dB','A03.wav giữ đoạn 0,78–1,34 giây','Chuẩn hóa đỉnh, tiền nhấn 0,97'],910,251,300,83);
takeaway(s,'Vùng màu xanh là đoạn VAD được đưa vào khâu phân tích phổ');break;}
 case 9:{img(s,'mfcc_real',60,187,1160,330);
table(s,[['Khung phân tích','Phân tích phổ','Đặc trưng mỗi khung'],['Hamming 25 ms, bước 10 ms','FFT 512, 40 dải Mel','13 + 13 + 13, cửa sổ delta 9']],65,506,1150,84,[360,370,420]);
takeaway(s,'C0 được giữ lại. Trục ngang của ba hình là thời gian sau VAD');break;}
 case 10:flow(s,['VAD, chuẩn hóa\nbiên độ','MFCC 39\nweighted CMN','Scaler train\n52 GMM–HMM','Điểm Forward\nTop-1, Top-5'],65,237,1150,115);points(s,['Số state theo âm vị, Gaussian covariance đường chéo','Augmentation train: tốc độ và nhiễu','E5 giữ bộ phân lớp HMM, bổ sung nhánh và cách chấm điểm'],75,408,1120,64,21);takeaway(s,'Baseline và E5 cùng giải bài toán 52 từ, cùng đầu vào MFCC39 và cùng giao thức SI');notes(s,['Baseline là V10 R3-M2, có adaptive VAD, weighted CMN và augmentation. Không dùng baseline 30 chiều hoặc M=4 của notebook Nhi cũ để đại diện pipeline này.'],[D.source_root+'/bai4/nhi/si_common.py']);break;
 case 11:flow(s,['q₁\nđầu từ','q₂','q₃','…','qS\ncuối từ'],80,250,1120,100);points(s,['Tự lặp cho phép thời gian lưu state dài ngắn khác nhau','Chuyển tiếp chỉ tiến một state, không quay ngược','R3: S = clip(3n_phon + 4, 3, floor(T_min/2))'],75,407,1120,67,21);takeaway(s,'Checkpoint có 7–16 state/từ, mã cho phép kết thúc ở state bất kỳ hợp lệ');notes(s,['State không phải nhãn âm vị do người gán. Đầu/cuối chỉ giải thích hướng thời gian. Topology không ép đi đến state cuối, cần thể hiện đúng điều này khi đọc path.'],[D.source_root+'/bai4/nhi/si_hmm.py',D.source_root+'/bai4/nhi/e5a_decoder.py']);break;
 case 12:chart(s,'bar',['Đường chéo','Đầy đủ'],[{name:'Tham số/Gaussian',values:[78,819],fill:T}],60,205,750,355,{barOptions:{direction:'column',gapWidth:100},hasLegend:false,yAxis:{min:0,max:900,title:'Trung bình + covariance'},dataLabels:{showValue:true,position:'outEnd',textStyle:{typeface:FONT,fontSize:'17pt'}}});head(s,'Với D = 39',880,205);points(s,['39 mean + 39 variance = 78','39 mean + 780 covariance = 819','Giảm khoảng 10,5 lần tham số mỗi Gaussian','MFCC giảm tương quan, nhưng độc lập chỉ là giả định xấp xỉ'],880,255,330,82);takeaway(s,'Số mẫu gốc ít nên covariance đường chéo giúp giảm phương sai ước lượng và chi phí EM');notes(s,['So sánh cùng một Gaussian, không tính trọng số mixture và transition. Đầy đủ có D(D+1)/2 phần tử covariance độc lập. Không khẳng định delta và MFCC hoàn toàn độc lập.'],[D.source_root+'/bai4/nhi/si_hmm.py']);break;
 case 13:flow(s,['Chia chuỗi đều\nkhởi tạo state','Split Gaussian\n±0,2σ','E-step\nposterior state/GMM','M-step\nμ, σ², π, A'],65,230,1150,115);tx(s,'EM formula','θ mới tối đa hóa kỳ vọng log P(X, q, k | θ)',75,402,1120,55,26,T,true);points(s,['Train giữ nhãn từ, state và thành phần Gaussian là biến ẩn','Tối đa 60 vòng EM, sàn phương sai 0,05'],75,499,1120,58,21);takeaway(s,'EM huấn luyện tham số âm học, Forward tính likelihood của từng từ khi nhận dạng');notes(s,['Không gọi Viterbi là thuật toán học EM. Cách khởi tạo chia đều và split là đúng mã FastGMMHMM; sàn phương sai hạn chế covariance suy biến.'],[D.source_root+'/bai4/nhi/si_hmm.py']);break;
 case 14:{img(s,'state_em_ref',60,188,1160,390);
takeaway(s,'Từ khởi tạo đến vòng 20, log-likelihood của thí nghiệm tăng từ −37.910 lên −37.173');break;}
 case 15:img(s,'em_actual',60,192,820,385);head(s,'Kiểm tra từ log đã lưu',910,205);points(s,['52 HMM, từ 40 đến 60 vòng','Sau vòng 20: trung vị đạt 98,70% mức tăng cuối','Có một bước giảm rất nhỏ','Hội tụ likelihood train chưa bảo đảm tổng quát hóa'],910,255,300,84);takeaway(s,'Độ tăng lớn tập trung ở các vòng đầu, sau đó các đường log-likelihood gần phẳng');notes(s,['Đường trái chuẩn hóa mức tăng cuối mỗi từ về1 để so xu hướng, không phải xác suất đúng. Phát hiện1 sai phân âm nên sửa khẳng định tăng đơn điệu tuyệt đối trong PDF gốc. Số liệu EM dùng đúng trọng số acoustic của checkpoint E5.'],[D.source_root+'/bai4/nhi/outputs/si_v14_vtln/refit/em_log_likelihood.csv']);break;
 case 16:{const items=[['Quy tắc state','Số state','M = 1','M = 2','M = 3'],['S cố định 7','7','—','86,44%','—'],['R5, tối đa 10','8–10','84,23%','87,60%','86,44%'],['R3 theo âm vị','7–16','83,94%','87,79%','86,54%']];
table(s,items,60,198,1160,261,[285,180,230,230,235]);
points(s,['Các cấu hình trong bảng dùng khởi tạo K-means. Dấu gạch là tổ hợp chưa chạy.','Giữ R3 và M = 2, đổi sang khởi tạo split giúp tăng từ 913 lên 915 WAV đúng.'],70,484,1130,56,17.5);
takeaway(s,'V10 R3-M2-split đạt 915/1.040 WAV đúng, tương ứng 87,98% trên 5 fold gốc');break;}
 case 17:{table(s,[['Mô hình','Top-1','F0 cao','F0 trầm'],...['E0-V10','E4','E5a VTLN'].map((a,i)=>{let m=metric[a];return [a,show(m.accuracy_pct)+'%  ('+m.correct+'/1.040)',m.high_correct+'/520',m.low_correct+'/520'];})],60,213,1160,264,[265,415,240,240]);
points(s,['E5a nhận đúng thêm 14 WAV so với E0-V10 và 5 WAV so với E4.','Nhóm F0 cao giữ 516/520. Mức tăng ròng nằm ở nhóm F0 trầm.'],70,493,1120,54,19);
takeaway(s,'87,98% của E4 ở đây thuộc 5 fold cân bằng F0');break;}
 case 18:{let wav=node(s,'Một WAV\nVAD và phổ',60,328,167,104);
let base=node(s,'MFCC thường\nCMN, scaler, MAP\nĐiểm Forward',335,217,270,123);
let warp=node(s,'Chọn alpha\nMel uốn, MFCC, MAP\nĐiểm Forward',335,426,270,123,'#F8EBDD');
let fuse=node(s,'Hợp 52 điểm\nw = 0,5',740,328,195,104);
let end=node(s,'Nhãn Top-1\nvà danh sách Top-5',1028,328,195,104);
arrow(s,wav,base);arrow(s,wav,warp);arrow(s,base,warp,'bottom','top');arrow(s,base,fuse);arrow(s,warp,fuse);arrow(s,fuse,end);
tx(s,'Branch detail','3 giả thuyết đầu',486,367,176,40,14,T,true);
takeaway(s,'E5a dùng ba giả thuyết đầu của nhánh thường để chọn α rồi chấm đủ 52 từ ở mỗi nhánh');break;}
 case 19:{img(s,'cmn_real',65,188,1160,340);
tx(s,'Equation','c′ₜ = cₜ − 0,5 × trung bình cepstrum có trọng số',69,536,1130,45,24,T,true);
takeaway(s,'wCMN xử lý C1–C12 của từng WAV. Scaler dùng thống kê đã học trên tập huấn luyện');break;}
 case 20:{img(s,'augment_real',60,193,1160,350);
tx(s,'Augmentation recipe','1 bản gốc + 4 mức tốc độ + 1 bản trộn nền 20 dB',70,552,1140,36,20,T,true);
takeaway(s,'1.040 WAV gốc tạo 6.240 chuỗi mỗi nhánh. Nền trộn lấy từ chính phần huấn luyện của fold');break;}
 case 21:{img(s,'map_real',60,186,820,385);
head(s,'Cách dùng prior',910,205);
points(s,['SAT học độ lệch trên train','K = 3 mỗi thành phần prior, τ = 0,5','MAP cập nhật bias hai vòng từ WAV hiện tại rồi chấm lại ứng viên'],910,252,300,102);
takeaway(s,'MAP dịch đặc trưng của WAV đang xét. Tham số HMM và prior đã học được giữ cố định');break;}
 case 22:{img(s,'warp_real',60,183,1160,395);
takeaway(s,'Hai hình dùng cùng WAV, biên VAD và thang màu. Alpha đổi vị trí các bộ lọc trên trục tần số');break;}
 case 23:{img(s,'alpha_real',60,184,1160,365);
tx(s,'Equation','J(α) = điểm pilot tốt nhất/khung − 0,15 × ((α − 1) / 0,05)²',68,548,1130,47,22,T,true);
takeaway(s,'A03.wav có ba giả thuyết đầu là Vào, Đầu và Sáu. Điểm có phạt cao nhất tại α = '+show(D.alpha));break;}
 case 24:{tx(s,'Equation','S(c) = (1 − w) × s₀(c)/T₀ + w × sα(c)/Tα',62,205,1150,62,27,T,true);
table(s,[['Điểm của nhãn Ngừng trên X10.wav','Điểm log/khung'],['Nhánh MFCC thường',show(D.fuse[0],4)],['Nhánh MFCC VTLN',show(D.fuse[1],4)],['Điểm hợp, w = 0,50',show(D.fuse[2],4)]],65,320,1150,243,[760,390]);
takeaway(s,'Mỗi điểm nhánh gồm log-likelihood Forward và điểm prior của MAP, sau đó chia số khung');break;}
 case 25:{img(s,'scores_real',60,185,1160,355);
tx(s,'Equation','P(X | λ) = tổng xác suất đồng thời P(X, q | λ) qua mọi chuỗi trạng thái q',68,550,1140,44,21,T,true);
takeaway(s,'X09.wav có nhãn thật Dừng. E5a chọn Xong vì điểm hợp của Xong đứng đầu');break;}
 case 26:{table(s,[['Trọng số nhánh VTLN','Đúng / 1.040 WAV','Top-1 trên fold cân bằng'],...valid.map(m=>[show(m.vtln_weight),m.correct,show(m.accuracy_pct)+'%'])],60,198,1160,280,[390,340,430]);
points(s,['Gói thi dùng w = 0,50, huấn luyện lại hai bộ 52 HMM trên 20 người A–T.','Cùng cấu hình đạt 911/1.040, tương ứng 87,60%, trên 5 fold gốc.'],70,493,1130,54,18.5);
takeaway(s,'87,69% là CV của cấu hình cố định. 88,46% là nested CV chọn cấu hình riêng theo fold');break;}
 case 27:{const w=['0,20','0,50','0,20','0,35','0,20'];
table(s,[['Fold ngoài','w của E5a','E4 đúng / 208','E5a đúng / 208','Chênh lệch'],...folds.map((f,i)=>[f,w[i],metric.E4[f+'_correct'],metric['E5a VTLN'][f+'_correct'],[0,'+4',0,'+1',0][i]]),['Tổng','—','915 / 1.040','920 / 1.040','+5']],60,185,1160,374,[218,225,244,253,220]);
takeaway(s,'E5a sửa đúng 14 WAV và sai thêm 9 WAV so với E4, tăng ròng 5 WAV trên cùng phân hoạch');break;}
 case 28:{table(s,[['Chỉ số','Điều kiện để tính đúng','Số WAV','Tỷ lệ'],['Top-1','Nhãn thật đứng đầu','185 / 260','71,15%'],['Top-3','Nhãn thật thuộc 3 hạng đầu','240 / 260','92,31%'],['Top-5','Nhãn thật thuộc 5 hạng đầu','248 / 260','95,38%']],60,215,1160,280,[205,470,245,240]);
tx(s,'Accuracy','Kết quả nhận dạng chính là Top-1, 71,15%',68,530,1130,50,25,T,true);
takeaway(s,'Cả ba chỉ số dùng mẫu số 260. Top-3 và Top-5 cho biết nhãn thật được xếp cao đến đâu');break;}
 case 29:{const a=ranks('X/X09.wav'),b=ranks('Y/Y50.wav');
table(s,[['File / nhãn thật','1','2','3','4','5'],['X09.wav / Dừng',...a],['Y50.wav / O',...b]],60,196,1160,198,[310,170,170,170,170,170]);
table(s,[['Mẫu','Top-1','Top-3','Top-5'],['X09.wav, nhãn thật hạng 2','Sai','Đúng','Đúng'],['Y50.wav, nhãn thật hạng 4','Sai','Sai','Đúng']],60,416,1160,156,[530,210,210,210]);
takeaway(s,'Nhãn máy trả về là ứng viên hạng 1, Xong với X09.wav và To với Y50.wav');break;}
 case 30:{let rows=D.summary.speakers;
chart(s,'bar',rows.map(r=>r.speaker),[{name:'Số đúng / 52',values:rows.map(r=>r.correct),fill:B}],60,189,805,393,{barOptions:{direction:'column',gapWidth:76},hasLegend:false,yAxis:{min:0,max:52,title:'Số WAV đúng'},dataLabels:{showValue:true,position:'outEnd',textStyle:{typeface:FONT,fontSize:'15pt'}}});
table(s,[['Người','Top-1'],...rows.map(r=>[r.speaker,show(r.accuracy_pct)+'%'])],912,222,293,289,[125,168]);
takeaway(s,'X và Z có tổng cộng 43/75 lỗi. V nhận dạng đúng 49/52 WAV');break;}
 case 31:{img(s,'confusion',60,172,690,426);
table(s,[['Nhãn thật','Dự đoán','Số WAV'],...D.pairs.map(r=>[r.true_label,r.predicted_label,r.count])],762,216,445,214,[148,167,130]);
tx(s,'Matrix total','Đường chéo 185 WAV\nNgoài đường chéo 75 WAV',778,480,421,75,20,T,true);
takeaway(s,'Ô viền cam đánh dấu O được nhận dạng thành To trên 3 trong 5 WAV của lớp O');break;}
 case 32:{chart(s,'bar',['Hạng 2','Hạng 3','Hạng 4','Hạng 5','Ngoài Top-5'],[{name:'Số WAV',values:[2,3,4,5,6].map(k=>D.ranks[k]),fill:O}],60,193,805,391,{barOptions:{direction:'column',gapWidth:77},hasLegend:false,yAxis:{min:0,max:35,title:'Số WAV nhận sai Top-1'},dataLabels:{showValue:true,position:'outEnd',textStyle:{typeface:FONT,fontSize:'15pt'}}});
head(s,'Tích lũy theo hạng',900,207);
points(s,['185 ở hạng 1','185 + 55 = 240 ở Top-3','240 + 8 = 248 ở Top-5','12 mẫu nằm ngoài Top-5'],900,263,310,73);
takeaway(s,'Mỗi WAV chỉ được tính một lần trong từng chỉ số. Các tập Top-1, Top-3 và Top-5 lồng nhau');break;}
 case 33:{img(s,'test_shift',60,185,825,395);
head(s,'Đối chiếu người nói',914,204);
points(s,['X có RMS toàn WAV trung vị −41,02 dBFS','Y có 21/52 WAV vượt phân vị 95% khoảng cách tới mẫu cùng từ trong train','Z có thời lượng theo từ khoảng 0,74 lần mức tham chiếu train'],914,253,304,111,17.5);
takeaway(s,'Ba người nói có dấu hiệu khác nhau về biên độ, vị trí trong không gian đặc trưng và thời lượng');break;}
 case 34:{img(s,'test_feature_shift',60,188,810,389);
head(s,'Cấu hình cố định',895,202,311);
points(s,['CV trên 5 fold gốc đạt 911/1.040. Test đạt 185/260.','Khoảng cách đặc trưng đo với tham chiếu từ train.','Lệch âm học là một dấu hiệu. Tập test chỉ có 5 người nói.'],895,262,309,105,17.5);
takeaway(s,'Chênh lệch CV–test phản ánh khả năng tổng quát hóa của gói E5a trên tập người nói mới');break;}
 case 35:{img(s,'paths_0',60,190,1160,370);
tx(s,'Legend','Xanh đậm  Nhánh MFCC thường                      Cam  Nhánh VTLN',72,558,1115,39,19,G);
takeaway(s,'Mỗi đường là chuỗi trạng thái tốt nhất của một nhánh với từ đã được Forward dự đoán');break;}
 case 36:{img(s,'paths_3',60,190,1160,370);
tx(s,'Legend','Tên mỗi hình ghi tệp, nhãn thật và nhãn dự đoán. Mỗi khung cách nhau 10 ms.',72,556,1135,42,18,G);
takeaway(s,'Đoạn ngang là ở lại một trạng thái. Bậc đi lên là chuyển sang trạng thái tiếp theo');break;}
 case 37:{tx(s,'Main result','71,15%',64,215,560,100,53,T,true);
tx(s,'Count','185/260 WAV đúng trên 5 người nói mới',69,333,1110,52,23,N);
points(s,['Baseline V10 đạt 87,98% trên 5 fold gốc.','E5a đạt 88,46% trong nested CV trên 5 fold cân bằng F0.','Trên test, nhãn thật nằm trong Top-3 ở 240 WAV và Top-5 ở 248 WAV.'],68,421,1130,54,20);
takeaway(s,'Kết quả nhận dạng cuối lấy nhãn hạng 1 từ điểm Forward hợp của hai nhánh');break;}
 }
 notes(s,[guides[n].text],[guides[n].locator]);
 }
 return{slideCount:presentation.slides.items.length,range:[input.start,input.end]};
}

export {H};
