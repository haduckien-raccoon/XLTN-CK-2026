"""Chép bảng phân tích âm tiết từ LEX_TXT của bai4/eda_b4.ipynb."""

LEX_TXT = """
1|ch|-|u|-|hỏi
2|v|-|ê|-|huyền
3|v|-|a|u|huyền
4|t|-|a|i|hỏi
5|đ|-|â|u|huyền
6|k|-|uô|i|sắc
7|k|-|ê|-|sắc
8|tr|-|ươ|k|sắc
9|d|-|ư|ng|huyền
10|ng|-|ư|ng|huyền
11|đ|-|o|k|nặng
12|t|-|iê|p|sắc
13|l|-|u|i|ngang
14|t|-|ơ|i|sắc
15|t|-|ă|ng|ngang
16|t|-|o|-|ngang
17|gi|-|a|m|hỏi
18|nh|-|o|-|hỏi
19|l|-|a|i|nặng
20|l|-|ă|p|nặng
21|nh|-|a|nh|ngang
22|ch|-|â|m|nặng
23|l|-|ư|u|ngang
24|x|w|a|-|sắc
25|h|w|i|-|hỏi
26|ch|-|ă|i|nặng
27|x|-|o|ng|ngang
28|đ|-|u|ng|sắc
29|s|-|a|i|ngang
30|gi|-|u|p|sắc
31|gi|-|ơ|-|huyền
32|ng|-|ă|i|huyền
33|t|-|ươ|i|ngang
34|k|-|o|-|sắc
35|kh|-|ô|ng|ngang
36|m|-|u|k|nặng
37|b|-|a|i|huyền
38|m|-|ô|t|nặng
39|h|-|a|i|ngang
40|b|-|a|-|ngang
41|b|-|ô|n|sắc
42|n|-|ă|m|ngang
43|s|-|a|u|sắc
44|b|-|ă|i|hỏi
45|t|-|a|m|sắc
46|ch|-|i|n|sắc
47|-|-|a|-|ngang
48|-|-|e|-|ngang
49|-|-|i|-|ngang
50|-|-|o|-|ngang
51|-|-|u|-|ngang
52|th+đ|-|ô+ia|-|hỏi+nặng
"""


def _count_phonemes():
    counts = {}
    for line in LEX_TXT.strip().splitlines():
        word, onset, medial, _, coda, _ = line.split("|")
        # Nhãn 52 có hai âm tiết: th–ô và đ–ia.
        counts[int(word)] = 4 if "+" in onset else 1 + sum(
            part != "-" for part in (onset, medial, coda)
        )
    return counts


N_PHON: dict[int, int] = _count_phonemes()
