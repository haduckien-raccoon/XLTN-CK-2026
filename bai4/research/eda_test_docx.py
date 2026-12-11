"""Create the report insert using the bundled documents runtime."""

import csv
from pathlib import Path
import subprocess
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'bai4/eda_test_outputs'
SKILL=Path('/home/haduckien/.codex/plugins/cache/openai-primary-runtime/documents/26.1209.12334/skills/documents')
doc=Document()
section=doc.sections[0]
section.page_width=Inches(8.5);section.page_height=Inches(11)
section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Inches(1)
for name in ('Normal','Title','Heading 1','Heading 2','Caption','Footer'):
    style=doc.styles[name];style.font.name='Times New Roman';style.font.color.rgb=RGBColor(0,0,0)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Times New Roman')
    for attr in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
        style.element.get_or_add_rPr().rFonts.attrib.pop(qn('w:'+attr),None)
doc.styles['Normal'].font.size=Pt(12)
doc.styles['Normal'].paragraph_format.line_spacing=1.1
doc.styles['Normal'].paragraph_format.space_before=Pt(0)
doc.styles['Normal'].paragraph_format.space_after=Pt(6)
doc.styles['Title'].font.size=Pt(18)
doc.styles['Title'].paragraph_format.space_after=Pt(10)
doc.styles['Heading 1'].font.size=Pt(15)
doc.styles['Heading 1'].paragraph_format.space_before=Pt(12)
doc.styles['Heading 1'].paragraph_format.space_after=Pt(6)
doc.styles['Heading 1'].paragraph_format.keep_with_next=True
doc.styles['Heading 2'].font.size=Pt(12)
doc.styles['Heading 2'].font.bold=True
doc.styles['Caption'].font.size=Pt(10)
doc.styles['Caption'].font.italic=True
for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')


def para(text,marker=None):
    p=doc.add_paragraph(text)
    if marker:p.add_run(marker)
    return p


def heading(text):doc.add_heading(text,1)


def add_table(headers,rows,widths):
    tab=doc.add_table(rows=1,cols=len(headers));tab.alignment=WD_TABLE_ALIGNMENT.CENTER;tab.autofit=False
    for i,(cell,text,width) in enumerate(zip(tab.rows[0].cells,headers,widths)):
        cell.text=text;cell.width=Inches(width)
        sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E7E6E6');cell._tc.get_or_add_tcPr().append(sh)
    repeat=OxmlElement('w:tblHeader');repeat.set(qn('w:val'),'true');tab.rows[0]._tr.get_or_add_trPr().append(repeat)
    for values in rows:
        cells=tab.add_row().cells
        for i,(cell,value,width) in enumerate(zip(cells,values,widths)):
            cell.text=str(value);cell.width=Inches(width)
    for ri,row in enumerate(tab.rows):
        cant=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cant)
        for ci,cell in enumerate(row.cells):
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
            for side in ('top','left','bottom','right'):
                el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
            tcpr.append(borders)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(4);p.paragraph_format.space_before=Pt(4)
                p.paragraph_format.keep_with_next=ri==0
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if ci==0 else WD_ALIGN_PARAGRAPH.RIGHT
                for run in p.runs:run.font.name='Times New Roman';run.font.size=Pt(10.5);run.bold=ri==0
    return tab


def exhibit(name,caption):
    p=doc.add_paragraph();p.paragraph_format.keep_with_next=True;p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(OUT/'figures'/name),width=Inches(6.3))
    p=doc.add_paragraph(caption,style='Caption');p.alignment=WD_ALIGN_PARAGRAPH.CENTER


doc.add_paragraph('Bài 4: Kết quả và phân tích tập test',style='Title')
para('Tập kiểm thử độc lập cho thấy mức giảm 12–16 điểm phần trăm so với các mốc CV tương ứng. '
     'Phân tích dưới đây phù hợp nhất với hạn chế khái quát hóa trước độ lệch âm học của người nói và điều kiện ghi âm mới, '
     'nổi bật ở X và Y. Các checkpoint được giữ nguyên; các đối chiếu chẩn đoán chỉ dùng để giải thích.', '[[DATA]]')
heading('1. Kết quả và điều kiện đánh giá')
add_table(['Mô hình/chế độ','CV (%)','Test đúng','Test (%)','Δ điểm %'],[
    ['V10, từng WAV','87,98','189/260','72,69','−15,29'],
    ['E5a cố định, từng WAV','87,60','185/260','71,15','−16,44'],
    ['V12 Inductive','83,46','185/260','71,15','−12,31'],
    ['V12 Batch','90,48','204/260','78,46','−12,02']], [2.5,.75,1.0,.75,1.0])
para('E5a cố định dùng VTLN w=0,5; mốc CV là 911/1.040 trên fold cũ. Mốc 920/1.040 (88,46%) '
     'đo quy trình nested chọn cấu hình riêng theo fold, cần trình bày tách biệt. Các mốc V12 là số liệu lịch sử; '
     'checkpoint test được refit lại đúng cấu hình trên A–T vì gói cũ không còn trên máy. '
     'V12 Batch dùng nhiều WAV không nhãn cùng thư mục để tính mean; V12 Inductive dùng mean đã học từ train cho từng WAV.')
para('Test có 260 WAV của 5 người U, V, X, Y, Z, đủ 52 từ/người; train có 1.040 WAV của 20 người A–T. '
     'Hai tập đều là 16 kHz, mono, PCM16. Không có clipping trong test, không trùng PCM giữa train/test, '
     'và mỗi lớp có cùng số lượng mẫu. Vì vậy chưa thấy lỗi định dạng, thiếu lớp hay lệch tần suất nhãn giải thích khoảng giảm.')
heading('2. Độ lệch âm học nổi bật ở X và Y')
para('Chỉ báo SNR trung vị giảm từ 44,12 dB ở train xuống 37,83 dB ở test. Chỉ báo này là P99−P10 năng lượng khung STFT, '
     'không phải SNR đo bằng tín hiệu sạch. X có giá trị thấp nhất 29,81 dB và RMS −41,02 dBFS; '
     'V10 đúng 30/52, E5a đúng 27/52 trên người này. Một phép đo bổ sung, chênh RMS vùng VAD với phần ngoài VAD, '
     'cũng giảm ở test. Nhiễu và điều kiện kênh có thể làm thay đổi phân bố đặc trưng MFCC.', '[[NOISE]]')
para('Âm lượng nhỏ đơn thuần chưa đủ giải thích: pipeline đã chuẩn hóa đỉnh và phép nhân gain ×4 '
     '(không clipping) giữ nguyên toàn bộ 260 dự đoán V10. Tăng gain không khôi phục độ tương phản tiếng nói–nền.')
with (OUT/'speaker_summary.csv').open(encoding='utf-8-sig') as f:people=[r for r in csv.DictReader(f) if r['split']=='test']
add_table(['Người','F0 (Hz)','SNR proxy','V10 đúng','E5a đúng'],[
    [r['speaker'],f"{float(r['f0_hz']):.1f}".replace('.',','),f"{float(r['snr_proxy_db']):.1f}".replace('.',','),
     f"{round(float(r['v10_acc'])/100*52)}/52",f"{round(float(r['e5a_acc'])/100*52)}/52"] for r in people],
    [1.0,1.1,1.5,1.2,1.2])
para('Theo ngưỡng F0 165 Hz đã dùng trong EDA train, test có 3 giọng cao và 2 thấp. X và Y đều có F0 cao '
     '(khoảng 229 và 219 Hz), nhưng V10 chỉ đạt 57,69% và 61,54%. Nhóm F0 cao giảm 99,23% CV xuống 71,79% test; '
     'nhóm thấp chỉ giảm 76,73% xuống 74,04%. Nếu chỉ đổi tỷ trọng nhóm theo test và giữ accuracy CV của từng nhóm, '
     'giá trị mô tả là 90,23%. Vì vậy cơ cấu cao/thấp không giải thích mức giảm; nhóm F0 không phải nhãn giới tính.')
exhibit('word_f0_accuracy.png','Hình 1. Accuracy V10 theo nhóm F0; CV dùng dự đoán ngoài fold, nhóm F0 theo ngưỡng có trước.')
para('Ở Y, 21/52 WAV (40,38%) vượt phân vị 95% khoảng cách tới prototype cùng từ của train, '
     'so với 5% trong train và 12,31% toàn test. Embedding gồm mean C1–C12 ở ba phần thời gian và log số khung, '
     'sau Weighted CMN; scaler và prototype chỉ học từ train. Mẫu train được đối chiếu leave-one-out. '
     'Phép đo này gợi ý lệch phổ/đặc trưng, nhưng không xác định được loại micro, vùng miền hoặc một nguyên nhân duy nhất.')
heading('3. Các phép đối chiếu giữ nguyên checkpoint')
para('Giữ nguyên checkpoint V12, đổi mean train sang mean của WAV không nhãn trong cùng thư mục test '
     'tăng từ 185 lên 204 WAV đúng (+19). Riêng Y tăng 28 lên 38/52 (+10); U +5, X +2, V +1, Z +1. '
     'Đây là bằng chứng độ lệch mean theo người nói có vai trò. Trừ mean cepstrum được dùng để bù một phần '
     'lệch ổn định của kênh/người nói; phép đo này không chứng minh kênh thu là nguyên nhân duy nhất.', '[[CMN]]')
exhibit('word_cmn_effect.png','Hình 2. Cùng checkpoint V12, chỉ thay mean dùng để chuẩn hóa. Kết quả theo thư mục là chế độ Batch.')
para('VAD có ảnh hưởng cục bộ: đổi vùng cắt V10 sang VAD EDA v2 cố định từ train cho 193/260, '
     'sửa 13 lỗi nhưng gây thêm 9 lỗi, ròng +4 WAV (+1,54 điểm %). Không WAV test nào dùng fallback; '
     'IoU trung vị giữa hai VAD gần nhau ở train/test (0,880/0,884). Hai vùng đều tự động, chưa có biên thủ công làm chuẩn. '
     'Do đó chưa thể quy phần lớn khoảng giảm cho cắt mất âm đầu/cuối. Chỉ dùng trim 30 dB làm kết quả giảm còn 115/260.')
para('Độ dài toàn file giảm 1,699 xuống 1,339 s (khoảng 21,2%), nhưng vùng VAD chỉ giảm 0,445 xuống 0,430 s '
     '(khoảng 3,4%). Riêng Z có tỷ lệ độ dài vùng VAD theo từng từ trung vị 0,739 so với train. '
     'Có 7 test ngắn hơn mọi mẫu train cùng từ theo số khung, chỉ 3/7 bị V10 nhận sai. Không mẫu test nào ít khung hơn số state HMM.')
para('Hai nhánh E5a riêng cho 184 WAV đúng (nhánh thường) và 183 (VTLN), so với 185 của bản trộn w=0,5. '
     'Mức chênh nhỏ không hỗ trợ giả thuyết phép trộn VTLN gây giảm hàng chục mẫu. Các phép thử này chỉ tách đóng góp '
     'thành phần đã fit; không chọn lại trọng số hay mô hình chính thức bằng test.')
heading('4. Đặc điểm lỗi và giới hạn kết luận')
para('Khi E5a sai, 63/75 lỗi (84%) còn có từ đúng trong Top-5; với V10 là 57/71 (80,28%). '
     'Các cặp O→To và Ngừng→Dừng cho thấy khó phân biệt các từ gần về âm học, đặc biệt khác ở phần biên ngắn. '
     'Chưa có alignment âm vị thủ công để xác nhận âm đầu/cuối bị mất. Top-k cao cũng không chứng minh mọi nhãn đúng; '
     'các ngoại lệ hạng xa cần được nghe lại trước khi kết luận đọc sai hay gán nhãn sai.')
para('Mỗi từ có 20 phát âm gốc trong full train và 16 trong một fold CV; tăng cường không thêm người nói độc lập. '
     'Kết quả test dao động mạnh theo 5 người nói và không cho phép tách phần trăm nguyên nhân của nhiễu, giọng hay VAD. '
     'Số liệu phù hợp với hạn chế khái quát hóa trước lệch âm học của cohort mới, nổi bật ở X/Y, '
     'kèm một số lỗi vùng cắt và phát âm ngắn ở Z. Mọi giả thuyết về thiết bị, vùng miền hay nhãn cần thêm kiểm chứng.')
para('Báo cáo giữ nguyên kết quả test đã chốt. Hướng kiểm chứng là nghe và gắn biên cho danh sách lỗi, '
     'bổ sung người nói/phiên ghi có điều kiện tương tự, rồi chọn các thay đổi bằng train-CV hoặc tập phát triển mới. '
     'Phụ lục tái lập gồm notebook eda_test_b4.ipynb, báo cáo REPORT_EDA_TEST.md, 18 hình EDA và các bảng CSV theo WAV/người/từ.')

footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
doc.core_properties.title='Bài 4: Kết quả và phân tích tập test'
doc.core_properties.subject='Kết quả 260 WAV và giải thích dựa trên EDA đối chiếu train/test'
doc.core_properties.author='Nhóm 12'
target=OUT/'BAI4_KET_QUA_VA_GIAI_THICH_TEST.docx'
doc.save(target)
notes=[('[[DATA]]','Nhóm 12, “EDA tập test Bài 4,” 11 tháng 12 năm 2026, analysis_summary.json; speaker_summary.csv; files_with_errors.csv; f0_standardization.csv. Mốc CV: kien/outputs/v10/validation_predictions.csv; nhi/outputs/si_v14_vtln/final_old/oof.csv; research/README.md.','', ''),
       ('[[NOISE]]','Yiu-Pong Lai and Man-Hung Siu, “Maximum Likelihood Normalization for Robust Speech Recognition,” Eurospeech (2003), sections 1 and 3, doi:10.21437/Eurospeech.2003-4.','Maximum Likelihood Normalization for Robust Speech Recognition','https://www.isca-archive.org/eurospeech_2003/lai03_eurospeech.pdf'),
       ('[[CMN]]','Martin Westphal, “The Use of Cepstral Means in Conversational Speech Recognition,” Eurospeech (1997), 1143–1146, doi:10.21437/Eurospeech.1997-120.','The Use of Cepstral Means in Conversational Speech Recognition','https://www.isca-archive.org/eurospeech_1997/westphal97_eurospeech.html')]
for i,(marker,text,link_text,url) in enumerate(notes):
    staged=OUT/f'.report-footnote-{i}.docx'
    command=[sys.executable,str(SKILL/'scripts/insert_note.py'),str(target),'--kind','footnote','--marker',marker,'--text',text,'--out',str(staged)]
    if url:command.extend(['--link-text',link_text,'--link-url',url])
    subprocess.run(command,check=True)
    staged.replace(target)
subprocess.run([sys.executable,str(SKILL/'scripts/footnotes_report.py'),str(target),'--require-footnotes'],check=True)
print(target)
