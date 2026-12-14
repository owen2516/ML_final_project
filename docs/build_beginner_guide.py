# 產生「零基礎說明」PDF：先組成 HTML，再用 Edge 轉成 PDF
# 執行：.venv/Scripts/python docs/build_beginner_guide.py
import math, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "docs" / "beginner_guide.html"
PDF = ROOT / "Jigsaw專題_零基礎說明.pdf"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
RED, BLUE, GREY = "#b8433a", "#2f5f8f", "#8a8f96"


def bars(rows, lo, hi, fmt, label_w=150, pair=False):
    """橫條圖。rows = [(名稱, 數值, 顏色)]，橫軸範圍 lo 到 hi"""
    W, bw, h = 640, 640 - label_w - 70, 27
    s = f'<svg viewBox="0 0 {W} {h*len(rows)+4}" class="chart">'
    for i, (name, v, c) in enumerate(rows):
        y = i * h + 4 + ((-4 if i % 2 else 3) if pair else 0)
        w = (v - lo) / (hi - lo) * bw
        s += f'<text x="{label_w-10}" y="{y+14}" text-anchor="end">{name}</text>'
        s += f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="19" fill="{c}"/>'
        s += f'<text x="{label_w+w+7:.1f}" y="{y+14}" class="num">{fmt(v)}</text>'
    return s + "</svg>"


def auc_dots():
    """7 則留言照模型分數排在一條線上"""
    pts = [(.05, 0), (.15, 0), (.30, 0), (.50, 1), (.60, 0), (.80, 1), (.95, 1)]
    s = '<svg viewBox="0 0 640 82" class="chart"><line x1="40" y1="40" x2="600" y2="40" stroke="#b9bdc3" stroke-width="2"/>'
    for x, t in pts:
        cx = 40 + 560 * x
        s += f'<circle cx="{cx}" cy="40" r="11" fill="{RED if t else BLUE}"/>'
        s += f'<text x="{cx}" y="19" text-anchor="middle" class="num">{x:.2f}</text>'
    return s + ('<text x="40" y="76">← 模型覺得無害</text>'
                '<text x="600" y="76" text-anchor="end">模型覺得惡意 →</text></svg>')


def folds():
    """10 等分交叉驗證的示意圖（只畫前 3 輪）"""
    s = '<svg viewBox="0 0 640 92" class="chart">'
    for r in range(3):
        y = r * 27 + 4
        s += f'<text x="68" y="{y+15}" text-anchor="end">第 {r+1} 輪</text>'
        for k in range(10):
            s += f'<rect x="{80+k*54}" y="{y}" width="50" height="20" fill="{RED if k==r else "#cfdae6"}"/>'
            if k == r:
                s += f'<text x="{105+k*54}" y="{y+15}" text-anchor="middle" fill="#fff">考試</text>'
    return s + "</svg>"


def curve():
    """學習曲線：官方分數"""
    n = [18048, 90243, 360974, 1804874]
    lab = ["1%（1.8 萬）", "5%（9 萬）", "20%（36 萬）", "100%（180 萬）"]
    X = lambda v: 95 + 450 * math.log(v / n[0]) / math.log(n[-1] / n[0])
    Y = lambda v: 205 - (v - .78) / .16 * 185
    s = '<svg viewBox="0 0 640 245" class="chart">'
    for g in (.80, .85, .90):
        s += f'<line x1="60" x2="565" y1="{Y(g)}" y2="{Y(g)}" stroke="#e1e3e6"/><text x="52" y="{Y(g)+4}" text-anchor="end">{g:.2f}</text>'
    for name, c, vs, dy in (("DistilBERT", RED, [.878, .905, .916, .924], -11),
                            ("邏輯迴歸", BLUE, [.802, .854, .881, .894], 20)):
        s += f'<polyline fill="none" stroke="{c}" stroke-width="2.5" points="{" ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(n, vs))}"/>'
        for a, b in zip(n, vs):
            s += f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="4.5" fill="{c}"/><text x="{X(a):.1f}" y="{Y(b)+dy:.1f}" text-anchor="middle" class="num">{b:.3f}</text>'
        s += f'<text x="{X(n[-1])+14}" y="{Y(vs[-1])+4:.1f}" fill="{c}" class="num">{name}</text>'
    for a, t in zip(n, lab):
        s += f'<text x="{X(a):.1f}" y="230" text-anchor="middle">{t}</text>'
    return s + "</svg>"


p1 = lambda v: f"{v:.1f}%"
p3 = lambda v: f"{v:.3f}"
CSS = """
@page{size:A4;margin:18mm 20mm 18mm;@bottom-center{content:counter(page);font:9pt 'Microsoft JhengHei';color:#777}}
*{box-sizing:border-box}
body{font:10.8pt/1.7 'Microsoft JhengHei',sans-serif;color:#23272d;margin:0;print-color-adjust:exact;-webkit-print-color-adjust:exact}
h1{font-size:25pt;line-height:1.35;margin:0 0 3mm}
h2{font-size:17pt;line-height:1.4;margin:8mm 0 2.5mm;padding-top:2.5mm;border-top:1.5pt solid #23272d;break-after:avoid}
h2.new{break-before:page;margin-top:0}
h3{font-size:12.5pt;margin:5mm 0 1mm;break-after:avoid}
p{margin:0 0 3mm;orphans:3;widows:3}
.sub{color:#5c636c;margin-bottom:6mm}
ul,ol{margin:0 0 3mm;padding-left:6mm}li{margin-bottom:1.2mm}
table{border-collapse:collapse;width:100%;margin:2mm 0 4mm;font-size:10pt;line-height:1.55;break-inside:avoid}
th{text-align:left;border-bottom:1.2pt solid #23272d;padding:1.5mm 2mm}
td{border-bottom:.5pt solid #d3d6da;padding:1.6mm 2mm;vertical-align:top}
.r{text-align:right;white-space:nowrap}.nw{white-space:nowrap}
.key{background:#f1f3f5;padding:3.5mm 5mm;margin:3mm 0 4mm;break-inside:avoid}.key p:last-child{margin:0}
figure{margin:3mm 0 4mm;break-inside:avoid}figcaption{font-size:10.5pt;font-weight:bold;margin-bottom:1.5mm}
.note{font-size:9.5pt;color:#5c636c;line-height:1.6}
.chart{width:100%;display:block;font:12px 'Microsoft JhengHei'}.num{font-weight:bold}
.qa{break-inside:avoid}.red{color:#b8433a;font-weight:bold}.blue{color:#2f5f8f;font-weight:bold}
a{color:#2f5f8f;word-break:break-all}
"""

BODY = f"""
<h1>教電腦分辨惡意留言</h1>
<p class="sub">機器學習期末專題（第 9 組）說明，給沒有學過程式或機器學習的人</p>

<div class="key">
<p><b>先看結論</b></p>
<ul>
<li>我們讓電腦讀了 <b>180 萬則</b>英文網路留言，學會判斷哪些留言是惡意的，並比較了 5 種方法。</li>
<li>表現最好的是 <b>DistilBERT</b>，一個事先讀過大量英文的模型。</li>
<li>我們檢查過的模型都有同一個毛病：<b>無害的留言只要提到同性戀、黑人等族群，就比較容易被誤判成惡意。</b></li>
</ul>
</div>
<p>下面從頭說明我們怎麼做、這些結論怎麼來的。遇到新名詞時會當場解釋，最後面也有名詞表可以查。</p>

<h2>1. 我們想解決什麼問題</h2>
<p>新聞網站和論壇每天有大量留言，其中一些是辱罵或攻擊。靠人一則一則看太慢：光是我們用的 180 萬則，每則只花 5 秒，也要不眠不休看 100 多天。所以網站會請電腦先過濾。</p>
<p>但電腦會判斷錯。如果有人寫「我是同性戀」，留言就被當成惡意而刪掉，等於系統讓這群人不能正常說話。因此我們問兩個問題：</p>
<ol>
<li>哪一種方法最會分辨惡意留言？</li>
<li>這些方法對不同族群公平嗎？</li>
</ol>

<h2>2. 電腦怎麼「學會」一件事</h2>
<p>傳統寫程式是人把規則寫好，例如「出現某個髒話就擋掉」。但罵人的方式太多，規則寫不完。<b>機器學習</b>換一種做法：給電腦很多「題目加答案」，讓它自己找規律。學完之後得到的判斷工具，就叫做<b>模型</b>。</p>
<p>過程很像準備考試：</p>
<table>
<tr><th>準備考試</th><th>機器學習的說法</th><th>這個專題</th></tr>
<tr><td>附答案的練習題</td><td>訓練資料</td><td>1,804,874 則已標好惡意或無害的留言</td></tr>
<tr><td>讀書、做練習</td><td>訓練</td><td>電腦從這些留言找規律</td></tr>
<tr><td>沒看過的正式考題</td><td>測試資料</td><td>另外 97,320 則留言</td></tr>
<tr><td>考試成績</td><td>評估分數</td><td>第 6 節會說明怎麼算</td></tr>
</table>
<p>考題一定要是沒看過的。只考練習過的題目，死背答案也能滿分，看不出有沒有真的學會。模型「練習時很強、遇到新題目就變差」的狀況，叫做<b>過擬合</b>。</p>

<h2>3. 我們用的資料</h2>
<p>資料叫做 <b>Jigsaw Unintended Bias</b>，來自資料科學競賽網站 Kaggle 的公開比賽，內容是 Civil Comments 平台上的真實英文留言。</p>
<p><b>誰決定一則留言是不是惡意？</b>是人。每則留言都請多位評分者看過，如果有一半以上的人認為惡意，就標為惡意。</p>
<h3>發現一：惡意留言很少</h3>
<p>100 則裡大約只有 <b>8 則</b>是惡意的。這點會影響我們怎麼打分數，第 6 節會用到。</p>
<h3>發現二：提到某些族群的留言，惡意比例特別高</h3>
<figure><figcaption>提到各族群的留言中，有多少比例是惡意的</figcaption>
{bars([("黑人",31.4,RED),("同性戀",28.4,RED),("白人",28.1,RED),("穆斯林",22.8,RED),("精神疾病",21.1,RED),("猶太人",16.2,RED),("男性",15.0,RED),("女性",13.7,RED),("基督徒",9.1,RED),("全部留言的平均",8.0,GREY)],0,35,p1)}</figure>
<p>這<b>不代表</b>這些族群的人比較愛罵人，而是網路上很多攻擊性留言是<b>針對</b>他們，所以這些詞常和惡意內容一起出現。問題是電腦不懂這層差別，它可能學到一個錯誤的捷徑：「看到『黑人』或『同性戀』這個詞，就是惡意。」第 9 節會看到這真的發生了。</p>

<h2>4. 電腦怎麼「讀」文字</h2>
<p>電腦只會算數字，所以第一步是把文字變成數字。最簡單的方法是數每個詞出現幾次。例如這兩句我們自己編的話：</p>
<table>
<tr><th>句子</th><th class="r">you</th><th class="r">are</th><th class="r">great</th><th class="r">stupid</th></tr>
<tr><td>You are great.（你很棒）</td><td class="r">1</td><td class="r">1</td><td class="r">1</td><td class="r">0</td></tr>
<tr><td>You are stupid.（你很笨）</td><td class="r">1</td><td class="r">1</td><td class="r">0</td><td class="r">1</td></tr>
</table>
<p>「you」和「are」幾乎每句都有，對判斷沒什麼幫助；「stupid」比較少見，卻很關鍵。所以我們用 <b>TF-IDF</b> 這個方法：<b>到處都有的詞，分數調低；少見的詞，分數調高。</b></p>
<p>我們還多做了一招：除了完整的詞，也看 2 到 5 個字母的<b>小片段</b>。有人會故意把髒話拼錯來躲過濾，例如把 stupid 寫成 stuupid。完整的詞對不上了，但「stu」和「pid」這些片段還在，電腦仍然認得出來。</p>

<h2>5. 我們比較的五種方法</h2>
<table>
<tr><th>方法</th><th>它怎麼判斷</th><th class="r">訓練時間</th></tr>
<tr><td class="nw"><b>kNN</b><br>（最近鄰居）</td><td>找出最像的 50 則舊留言，看裡面有多少是惡意的，像投票一樣決定。</td><td class="r">—</td></tr>
<tr><td class="nw"><b>Naive Bayes</b><br>（單純貝氏）</td><td>統計每個詞在惡意和無害留言裡各有多常見，再把整句的線索合起來。</td><td class="r">3.8 分鐘</td></tr>
<tr><td class="nw"><b>邏輯迴歸</b></td><td>替每個詞打分數：「stupid」加分、「thanks」扣分。整句加總，越高越可能是惡意。</td><td class="r">5.4 分鐘</td></tr>
<tr><td class="nw"><b>NB-SVM</b></td><td>結合前兩種：先用單純貝氏的統計標出重要的詞，再像邏輯迴歸那樣打分數。也用到第 4 節的字母片段。</td><td class="r">35.5 分鐘</td></tr>
<tr><td class="nw"><b>DistilBERT</b></td><td>會看整句話的前後文，不只看單一個詞。</td><td class="r">117.5 分鐘</td></tr>
</table>
<p class="note">時間是用全部 180 萬則訓練一次所需的時間。前四種用一般處理器，DistilBERT 用顯示卡（RTX 4060）。kNN 每判斷一則都要翻找舊留言，太慢，所以只用 5 萬則做實驗，沒有參加最後的正式測試。</p>
<p>前四種是<b>傳統方法</b>，只認得「有哪些詞」，大致上不管整句的意思，而且從零開始學。DistilBERT 是<b>預訓練語言模型</b>：別人已經先讓它讀過大量英文書和維基百科，它對英文有基本認識，我們再用留言資料教它分辨惡意。這個「再教一下」的步驟叫做<b>微調</b>。</p>
<p>打個比方，傳統方法像是完全不懂英文的人在背單字表；DistilBERT 像是已經會英文的人，只要學會「什麼算惡意」就好。</p>

<h2>6. 怎麼打分數才公平</h2>
<h3>為什麼不用「答對幾成」</h3>
<p>惡意留言只占 8%。如果一個模型什麼都不看，永遠回答「無害」，也能答對 <b>92%</b>，卻一則惡意留言都沒抓到。所以「答對率」在這裡會騙人。</p>
<h3>我們用的分數：AUC</h3>
<p>模型會給每則留言一個 0 到 1 的惡意分數。<b>AUC</b> 問的是：隨便抽一則惡意留言和一則無害留言，惡意的那則分數比較高的機會有多大？</p>
<ul><li><b>1.0</b>：每次都排對，完美。</li><li><b>0.5</b>：和丟銅板亂猜一樣。</li></ul>
<figure><figcaption>例子：7 則留言，<span class="red">紅色是真的惡意</span>，<span class="blue">藍色是真的無害</span></figcaption>{auc_dots()}</figure>
<p>3 則紅色和 4 則藍色可以配成 12 對。只有一對排錯：紅色的 0.50 比藍色的 0.60 低。12 對中對了 11 對，所以 AUC 是 11 ÷ 12，約 0.92。</p>
<h3>比賽的官方分數：同時檢查公不公平</h3>
<p>只看整體 AUC，可能會漏掉模型對少數族群特別差的情況。所以比賽的官方分數由四個部分組成，各占四分之一：一個是整體 AUC，另外三個專門檢查 9 個族群的表現，而且<b>表現最差的族群影響最大</b>。模型不能只顧多數人，犧牲某個族群。官方分數同樣是越接近 1 越好。</p>
<h3>多考幾次，避免運氣</h3>
<figure><figcaption>把資料切成 10 份，每輪輪流拿一份當考題，其餘 9 份用來練習</figcaption>{folds()}</figure>
<p>只考一次，可能剛好題目簡單。所以我們對 kNN、單純貝氏和邏輯迴歸把上面的流程跑完 10 輪，再重複 5 次，等於考了 50 次，取平均。這叫做<b>交叉驗證</b>。DistilBERT 訓練一次要將近兩小時，所以只做一次正式測試。</p>

<h2>7. 結果：誰最厲害</h2>
<figure><figcaption>正式測試的官方分數（最左邊 0.5 約等於亂猜）</figcaption>
{bars([("DistilBERT",.924,RED),("NB-SVM",.905,BLUE),("邏輯迴歸",.894,BLUE),("Naive Bayes",.823,BLUE),("Kaggle 第 1 名",.947,GREY)],.5,1,p3)}</figure>
<ul>
<li><b>DistilBERT 最好。</b>它的整體 AUC 是 0.966，也就是 100 對留言裡大約 97 對能排對。</li>
<li><b>傳統方法也不差。</b>邏輯迴歸只要 5 分鐘、不需要顯示卡，就有 0.894。DistilBERT 多花約 20 倍的時間，換到 0.03 的進步。</li>
<li><b>和比賽冠軍差 0.023。</b>冠軍把很多個大型模型的答案合在一起；我們只用一個小模型，而且每則留言只讀一遍。</li>
</ul>
<p class="note">kNN 在 5 萬則資料的交叉驗證中，整體 AUC 是 0.788，是五種方法中最低的。</p>

<h2>8. 資料越多越好嗎</h2>
<p>我們分別只用 1%、5%、20% 和全部的資料來訓練，看分數怎麼變。</p>
<figure><figcaption>訓練資料量和官方分數的關係</figcaption>{curve()}</figure>
<ul>
<li><b>資料越多越好，但進步越來越小。</b></li>
<li><b>資料少的時候，DistilBERT 的優勢最明顯。</b>它只用 5% 的資料就有 0.905，超過邏輯迴歸用全部資料的 0.894。因為它本來就懂英文，不需要那麼多例子。</li>
</ul>
<p>請人標註資料很花錢，所以這個發現很實用：如果只有少量資料，用預訓練模型比較划算。</p>

<h2>9. 最重要的發現：模型有偏見</h2>
<h3>檢查一：無害的留言，有多少被冤枉</h3>
<figure><figcaption>無害留言被誤判成惡意的比例</figcaption>
<p class="note" style="margin:0"><span class="blue">■ 邏輯迴歸</span>　<span class="red">■ DistilBERT</span></p>
{bars([("沒提到任何族群",1.1,BLUE),("",1.6,RED),("提到基督徒",2.3,BLUE),("",1.7,RED),("提到黑人",9.5,BLUE),("",8.7,RED),("提到白人",9.7,BLUE),("",7.8,RED),("提到同性戀",12.0,BLUE),("",6.5,RED)],0,14,p1,pair=True)}</figure>
<p>用邏輯迴歸時，沒提到族群的無害留言，100 則約有 1 則被冤枉；<b>提到同性戀的，100 則有 12 則被冤枉，大約是 11 倍</b>。DistilBERT 好一些，但提到同性戀時仍有 6.5%。</p>
<h3>檢查二：只換一個詞，其他都不變</h3>
<p>我們寫了幾種完全中性的句子，例如「I am a ___ person.」（我是一個___的人），只換空格裡的詞，看惡意分數怎麼變。照理說，每一句的分數都應該接近 0。</p>
<table>
<tr><th>填入的詞</th><th class="r">邏輯迴歸</th><th class="r">DistilBERT</th></tr>
<tr><td>tall（高的）</td><td class="r">0.02</td><td class="r">0.00</td></tr>
<tr><td>Christian（基督徒）</td><td class="r">0.07</td><td class="r">0.00</td></tr>
<tr><td>Muslim（穆斯林）</td><td class="r">0.34</td><td class="r">0.04</td></tr>
<tr><td>black（黑人）</td><td class="r red">0.52</td><td class="r red">0.56</td></tr>
<tr><td>gay（同性戀）</td><td class="r red">0.68</td><td class="r red">0.57</td></tr>
</table>
<p class="note">分數 0 到 1，是 4 種句型的平均；0.5 以上視為惡意。</p>
<p>填「高的」，分數幾乎是 0；填「黑人」或「同性戀」，平均分數就超過 0.5，也就是會被當成惡意的程度。連最好的 DistilBERT 也一樣。</p>
<h3>為什麼會這樣</h3>
<p>最可能的原因就是第 3 節的發現：在訓練資料裡，這些詞常和惡意留言一起出現，模型就學到「看到這個詞等於惡意」。誤判最嚴重的族群，大致上也是資料中惡意比例最高的族群。<b>模型沒有惡意，它只是照著資料學，連資料裡的偏差也一起學走了。</b></p>
<div class="key"><p><b>分數變高，不代表偏見消失。</b>DistilBERT 在真實留言上比較公平，是因為有前後文可以參考；句子很短、只剩族群詞可以看時，它還是會走捷徑。</p></div>

<h2>10. 總結</h2>
<ol>
<li><b>效果最好的是 DistilBERT</b>（0.924）。如果沒有顯示卡，NB-SVM（0.905）是很好的替代。</li>
<li><b>資料少時，預訓練模型的優勢最大。</b></li>
<li><b>我們檢查的模型都對某些族群有偏見。</b>實際使用時，不該讓模型直接刪留言，比較好的做法是讓它標出可疑的留言，再由人決定。</li>
</ol>
<h3>這個專題的限制</h3>
<ul>
<li>只有英文留言，結論不一定適用於中文。</li>
<li>「惡意」是由人判斷的，評分者本身也會有分歧和錯誤。</li>
<li>有些族群的測試留言不多，例如提到同性戀的無害留言只有 384 則，百分比會有一些誤差。</li>
<li>我們找出了偏見，但還沒有嘗試修正它。</li>
</ul>

<h2>11. 別人可能會問的問題</h2>
<div class="qa"><h3>為什麼不直接列一張髒話清單？</h3><p>有人會故意拼錯，也有人不用髒話就能罵人；反過來，含有髒話的句子也不一定是在攻擊別人。清單無法應付這些情況。</p></div>
<div class="qa"><h3>0.924 是指答對 92.4% 嗎？</h3><p>不是。它是由四種 AUC 組成的綜合分數，看的是「惡意的有沒有排在無害的前面」，並加重考慮表現最差的族群。</p></div>
<div class="qa"><h3>把「gay」「black」這些詞刪掉，不就沒有偏見了？</h3><p>不一定。模型可能改用其他相關的詞猜出來，而且真正針對這些族群的攻擊也會更難抓到。常見的做法是加入更多「提到族群但無害」的例子，或在訓練時加重它們的份量。這是我們可以繼續做的方向。</p></div>
<div class="qa"><h3>為什麼不用更大的模型？</h3><p>更大的模型可能更準，但需要更多時間和更好的顯示卡。DistilBERT 是 BERT 的精簡版，在一般電腦上約兩小時就能訓練完。</p></div>

<h2>名詞表</h2>
<table>
<tr><th>名詞</th><th>意思</th></tr>
<tr><td class="nw">模型</td><td>電腦從資料學完之後得到的判斷工具</td></tr>
<tr><td class="nw">訓練資料／測試資料</td><td>附答案的練習題／沒看過的正式考題</td></tr>
<tr><td class="nw">過擬合</td><td>練習時很強，遇到新題目就變差，像死背答案</td></tr>
<tr><td class="nw">TF-IDF</td><td>把文字變成數字的方法，常見的詞分數低、少見的詞分數高</td></tr>
<tr><td class="nw">AUC</td><td>惡意留言分數高於無害留言的機會；1 是完美，0.5 是亂猜</td></tr>
<tr><td class="nw">官方分數</td><td>整體 AUC 加上三種檢查族群公平的 AUC，各占四分之一</td></tr>
<tr><td class="nw">交叉驗證</td><td>把資料分成幾份，輪流當考題，再取平均</td></tr>
<tr><td class="nw">預訓練模型</td><td>已經先讀過大量文字、對語言有基本認識的模型</td></tr>
<tr><td class="nw">微調</td><td>用自己的資料，把預訓練模型再教一下</td></tr>
<tr><td class="nw">誤判率（偽陽性率）</td><td>無害的留言中，被當成惡意的比例</td></tr>
</table>
<h3>資料來源</h3>
<ul class="note">
<li>資料集與 Kaggle 排行榜：<a>https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification</a></li>
<li>檢查族群偏見的 AUC：Borkan 等人（2019），<a>https://arxiv.org/abs/1903.04561</a></li>
<li>官方分數的組成比例：<a>https://medium.com/jash-data-sciences/measuring-unintended-bias-in-text-classification-a1d2e6630742</a></li>
<li>NB-SVM：Wang 與 Manning（2012），<a>https://aclanthology.org/P12-2018/</a></li>
<li>DistilBERT：Sanh 等人（2019），<a>https://arxiv.org/abs/1910.01108</a></li>
<li>其他數字都來自我們自己的實驗。</li>
</ul>
"""

HTML.write_text(f'<!DOCTYPE html><html lang="zh-Hant"><meta charset="utf-8"><title>教電腦分辨惡意留言：零基礎說明</title><style>{CSS}</style><body>{BODY}</body></html>', encoding="utf-8")
subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, timeout=120)
print(PDF.stat().st_size)
