"""Build the technical report, slides and README table from the saved result files."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor as PRGB
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches as In, Pt as P

from adbandit.data import load_log, logged_regret
from adbandit.experiments import COLORS, SCENARIOS, load_tuned

ART, CH, OUT = ROOT / "artifacts", ROOT / "artifacts" / "charts", ROOT / "reports"
ev = pd.read_csv(ART / "evaluation_results.csv")
pairs = pd.read_csv(ART / "paired_differences.csv")
tuned, log = load_tuned(), load_log()
TEXTBOOK = "UCB (textbook c=1.41)"
ORDER = ["UCB", "Epsilon-greedy", "Thompson sampling", "Test-then-commit", TEXTBOOK, "Random"]


def row(strategy, rounds, scenario="Dataset ads"):
    return ev[(ev.strategy == strategy) & (ev["rounds"] == rounds) & (ev.scenario == scenario)].iloc[0]


def pm(strategy, rounds, scenario="Dataset ads"):
    r = row(strategy, rounds, scenario)
    return f"{r.regret:.1f} ± {r.regret_ci95:.1f}"


def diff(strategy, rounds, scenario="Dataset ads"):
    r = pairs[(pairs.strategy == strategy) & (pairs["rounds"] == rounds) & (pairs.scenario == scenario)].iloc[0]
    return r.extra_regret_vs_thompson, r.ci95


eps, c, trials = tuned["Epsilon-greedy"]["epsilon"], tuned["UCB"]["c"], tuned["Test-then-commit"]["trials"]
ads = log.groupby("selected_ad_id").agg(n=("click_reward", "size"), k=("click_reward", "sum"),
                                        obs=("click_reward", "mean"), true=("simulated_true_ctr", "first"))
clicks, rand_exp = int(log.click_reward.sum()), ads.true.mean() * len(log)
best_exp, log_reg = ads.true.max() * len(log), logged_regret(log).sum()


# ---------------------------------------------------------------- README table
def readme():
    lines = ["| Strategy | Regret, 2,000 rounds | Regret, 10,000 rounds | Found the best ad by 10,000 |", "|---|---|---|---|"]
    lines += [f"| {s} | {pm(s, 2000)} | {pm(s, 10000)} | {row(s, 10000).found_best_rate:.1%} |" for s in ORDER]
    p = ROOT / "README.md"
    text = re.sub(r"<!-- results -->.*?(?=\n- Tuned UCB)", lambda _: "<!-- results -->\n" + "\n".join(lines) + "\n",
                  p.read_text(encoding="utf-8"), flags=re.S)
    p.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- Report
def report():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Inches(8.27), Inches(11.69)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
    for name, size, before, after in (("Normal", 11, 0, 7), ("Title", 26, 0, 4), ("Heading 1", 16, 18, 6), ("Heading 2", 13, 12, 4),
                                      ("Caption", 9, 2, 12), ("List Bullet", 11, 0, 4)):
        st = d.styles[name]
        st.font.name, st.font.size = "Calibri", Pt(size)
        fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
        for a in list(fonts.attrib):
            if "Theme" in a:
                del fonts.attrib[a]
        fonts.set(qn("w:hAnsi"), "Calibri")
        st.font.color.rgb = RGBColor(0x19, 0x19, 0x19)
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
    d.styles["Caption"].font.bold = False
    d.styles["Caption"].font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    border = d.styles["Title"].element.pPr.find(qn("w:pBdr"))
    if border is not None:
        d.styles["Title"].element.pPr.remove(border)

    def para(text, style=None):
        p = d.add_paragraph(style=style)
        for i, part in enumerate(text.split("**")):
            p.add_run(part).bold = bool(i % 2)
        return p

    bullets = lambda items: [para(i, "List Bullet") for i in items]
    captions = {"Table": 0, "Figure": 0}

    def caption(kind, text, before=False):
        captions[kind] += 1
        p = d.add_paragraph(f"{kind} {captions[kind]}. {text}", style="Caption")
        if before:
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(4)

    def table(text, header, rows, widths):
        caption("Table", text, before=True)
        t = d.add_table(rows=0, cols=len(header))
        t.style, t.autofit = "Table Grid", False
        for i, values in enumerate([header, *rows]):
            tr = t.add_row()
            pr = tr._tr.get_or_add_trPr()
            pr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                pr.append(OxmlElement("w:tblHeader"))
            for j, (cell, v) in enumerate(zip(tr.cells, values)):
                cell.width = Inches(widths[j])
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = i < len(rows)
                run = p.add_run(str(v)); run.font.size = Pt(9.5); run.bold = i == 0
                if re.fullmatch(r"[\d.,%± -]+", str(v)):
                    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                if i == 0:
                    shade = OxmlElement("w:shd")
                    for k, val in (("val", "clear"), ("color", "auto"), ("fill", "E8F0FB")):
                        shade.set(qn(f"w:{k}"), val)
                    cell._tc.get_or_add_tcPr().append(shade)
        d.add_paragraph().paragraph_format.space_after = Pt(4)

    def figure(name, text, alt):
        p = d.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(2)
        pic = p.add_run().add_picture(str(CH / name), width=Inches(6.27))
        pic._inline.docPr.set("descr", alt)
        caption("Figure", text)

    h1, h2 = (lambda t: d.add_heading(t, 1)), (lambda t: d.add_heading(t, 2))

    d.add_paragraph("AI-Based Advertisement Selection System", style="Title")
    para("Technical report. Machine learning internship project 13, Big Bucks Innovation Private Limited.")
    para("**All data and results in this report are simulated.** No figure is a real campaign result or a prediction of one.")

    h1("1. Summary")
    ud, uc = diff("UCB", 10000)
    para("A platform has several ads for one placement and does not know which attracts the most clicks. We built a simulator in which an "
         "agent chooses an ad, sees a simulated click or no click, and learns. We compared three learning strategies with a random "
         "baseline and a rule-based baseline over 2,000 and 10,000 rounds, using 200 random seeds that were not used for tuning.")
    bullets([
        f"**All three learning strategies beat random selection clearly.** After 2,000 rounds random selection lost {row('Random', 2000).regret:.0f} "
        f"expected clicks; the learners lost {row('UCB', 2000).regret:.0f} to {row('Thompson sampling', 2000).regret:.0f}.",
        f"**Tuned UCB had the lowest regret over 2,000 rounds** ({pm('UCB', 2000)}).",
        f"**Over 10,000 rounds UCB and Thompson sampling cannot be separated** (difference {abs(ud):.1f} ± {uc:.1f}). Thompson sampling "
        f"identified the best ad in {row('Thompson sampling', 10000).found_best_rate:.1%} of runs, against {row('UCB', 10000).found_best_rate:.1%} for UCB.",
        f"**UCB depends on its setting.** With the textbook value it lost {row(TEXTBOOK, 2000).regret:.0f} expected clicks, close to random.",
    ])

    h1("2. Problem and approach")
    para("This is a multi-armed bandit problem, not supervised classification. The data has no viewer features to predict from, and the agent "
         "learns the outcome only of the ad it shows. It must balance **exploitation**, showing the ad that looks best, against "
         "**exploration**, showing others to learn more about them.")
    para("The **reward** is 1 for a simulated click and 0 otherwise. **Regret** in a round is the best ad's true click-through rate (CTR) minus the "
         "chosen ad's true CTR, added up over rounds. It is the expected number of clicks lost by not always showing the best ad.")

    h1("3. Supplied dataset")
    para("The file records 20 simulated experiments of 250 rounds each (5,000 rows, 6 columns). It has no missing values or duplicate rounds, and "
         f"its running CTR estimates match our recalculation. Clicks are rare: {clicks} in 5,000 rounds ({clicks / len(log):.2%}).")
    table("Ads in the supplied log", ["Ad", "Times shown", "Clicks", "Observed CTR", "Simulated true CTR"],
          [[f"Ad {i}", f"{r.n:,.0f}", f"{r.k:.0f}", f"{r.obs:.2%}", f"{r.true:.1%}"] for i, r in ads.iterrows()], [1.0, 1.2, 1.0, 1.4, 1.67])
    bullets([
        f"**The logged agent performed worse than random selection would be expected to.** It showed ad 0, the weakest, in {ads.n[0] / len(log):.0%} of rounds. "
        f"It got {clicks} clicks; random selection would expect about {rand_exp:.0f} and always showing the best ad {best_exp:.0f}. Its total regret is {log_reg:.0f}.",
        "**250 rounds is too short.** The log's observed rates put ad 2 slightly ahead of ad 3, although ad 3 is truly better.",
        "**The log cannot replay a new strategy directly.** It does not say what would have happened had another ad been shown. We therefore used its "
        "five true CTRs to set up a simulator and generated new clicks.",
    ])

    h1("4. Method")
    h2("4.1 Strategies")
    table("Strategies compared", ["Strategy", "Rule", "Setting"], [
        ["Epsilon-greedy", "Shows the current leader, or a random ad with probability epsilon", f"epsilon = {eps}"],
        ["UCB", "Highest estimate + c × √(ln t / times shown)", f"c = {c}"],
        ["Thompson sampling", "Draws a CTR for each ad from its Beta posterior and shows the highest draw", "Beta(1, 1) prior; not tuned"],
        ["Test-then-commit", "Rule-based baseline: tests each ad equally, then keeps the leader", f"{trials} trials per ad"],
        ["Random", "Baseline: every ad equally likely", "None"]], [1.5, 3.17, 1.6])
    para("Ties are broken at random. Otherwise the first ad would be favoured while every estimate is still zero.")
    h2("4.2 Tuning and testing")
    bullets([
        "**Tuning:** eight values per setting, 200 seeds (10000 to 10199), 2,000 rounds, dataset ads. The value with the lowest mean regret was kept.",
        "**Testing:** 200 different seeds (0 to 199), at 2,000 and 10,000 rounds.",
        "**Paired comparison:** for a given seed, all strategies face the same click draws, which removes some of the luck from comparisons.",
        "**Uncertainty:** ± values are 95% confidence intervals for the mean across seeds. They are not adjusted for making many comparisons.",
    ])
    figure("tuning.png", "Regret for each candidate setting on the tuning seeds. Bars show 95% confidence intervals.",
           "Three line charts of tuning regret against epsilon, c and trials per ad")
    para("UCB's best region is narrow and far below the textbook value of 1.41. That value suits rewards spread across 0 to 1; at CTRs of a few "
         "percent its bonus swamps the differences between ads. Epsilon-greedy is much less sensitive between 0.05 and 0.2.")

    h1("5. Results")
    for n, title in ((2000, "Dataset ads, 2,000 rounds, 200 test seeds"), (10000, "Dataset ads, 10,000 rounds, 200 test seeds")):
        table(title, ["Strategy", "Clicks", "Average reward", "Regret", "Best ad shown", "Found best ad"],
              [[s, f"{r.clicks:.0f}", f"{r.average_reward:.2%}", pm(s, n), f"{r.best_ad_share:.0%}", f"{r.found_best_rate:.1%}"]
               for s in ORDER for r in [row(s, n)]], [1.77, 0.75, 0.95, 1.1, 0.85, 0.85])
    para("“Found best ad” is the share of runs in which the ad with the highest final estimate is truly the best. Random selection scores well on it because "
         "it tests every ad heavily, yet it never uses what it learned. That is why regret, not identification, is the main measure.")
    figure("regret.png", "Cumulative regret on the dataset ads.", "Line chart of cumulative regret over 10,000 rounds for five strategies; random is highest and UCB lowest")
    figure("reward.png", "Cumulative simulated clicks on the dataset ads.", "Line chart of cumulative simulated clicks over 10,000 rounds for five strategies")
    figure("selection_share.png", "Share of rounds given to each ad over 2,000 rounds. True CTRs are shown under the ad names.",
           "Bar charts of selection share per ad for each strategy")
    h2("5.1 Exploration versus exploitation")
    figure("exploration.png", "Share of rounds in which the ad shown was not the one with the highest estimate at that moment.",
           "Line chart of the share of rounds not showing the current leader")
    bullets([
        "**Epsilon-greedy** explores at a constant rate, so it keeps paying for tests long after they are useful.",
        "**Thompson sampling** explores heavily at first and less as evidence builds up. It pays more early and shows the best ad most often by the end.",
        "**Tuned UCB** explores little. This is cheap on average, but some runs settle on the wrong ad, so its results vary more between runs.",
        "**Test-then-commit** is not exploring in this chart after its test phase. It keeps its pick even when that ad's estimate later falls below another's.",
    ])
    figure("best_ad_share.png", "How often each strategy shows the truly best ad.", "Line chart of the share of rounds showing the best ad")
    h2("5.2 Other scenarios")
    table("Regret after 2,000 rounds, settings unchanged", ["Strategy", *SCENARIOS],
          [[s, *[pm(s, 2000, k) for k in SCENARIOS]] for s in ORDER], [1.75, 1.13, 1.13, 1.13, 1.13])
    para("“Clear winner” has one ad at 15% against 2 to 5%. “Near tie” has five ads between 6% and 7%. “Many ads” has 15 ads between 1% and 8%. "
         "Tuned UCB is lowest or level in each. In the near tie the learners cannot be told apart, and choosing wrongly costs little. "
         "With 15 ads, Thompson sampling spends much of the run testing and falls behind.")

    h1("6. Recommendation")
    bullets([
        "**When the CTR range is roughly known and runs are short,** use tuned UCB.",
        "**When nothing can be tuned in advance, or runs are long,** use Thompson sampling. We saved a trained Thompson sampling agent as the reusable component for this reason.",
    ])
    para("Both statements apply to this simulator only.")

    h1("7. Testing")
    para("Automated tests check the reward and regret arithmetic against hand calculations, the UCB formula, random tie-breaking, exploration limits, "
         "reproducibility from seeds, dataset validity, saving and loading the agent, and the main dashboard interactions. "
         "Strategy performance was measured only on seeds not used for tuning.")

    h1("8. Assumptions and limitations")
    bullets([
        "**The simulated probabilities do not establish real campaign performance.** They were set by the dataset's author, not measured from viewers.",
        "**CTRs are fixed.** Real ones change with time, season, competition and ad fatigue.",
        "**Every viewer is identical.** There are no viewer or page features.",
        "**Feedback is instant and complete.** Real clicks can be delayed, accidental or fraudulent.",
        "**A click is not a sale.** The reward ignores conversions, revenue, cost and budgets.",
        "**Tuned strategies have an advantage.** They were tuned on the same five CTRs they are mainly tested on, though with different seeds. The other scenarios reduce this concern but do not remove it.",
    ])

    h1("9. Responsible use")
    bullets([
        "Label all output from this system as simulated. The dashboard and its CSV exports do so.",
        "The project uses no personal data. A real system would need a lawful basis, consent where required and data minimisation.",
        "Optimising only for clicks can favour misleading ads and can show ads unevenly across groups. A real system needs content rules and fairness checks.",
        "Run a controlled live test, with a random holdout group, before making any real decision.",
    ])
    d.core_properties.title = "AI-Based Advertisement Selection System: technical report"
    d.core_properties.author = ""
    d.save(OUT / "Technical_Report.docx")


# ---------------------------------------------------------------- Slides
def slides():
    INK, GREY, DARK, PALE, WHITE = (PRGB.from_string(x) for x in ("191919", "555555", "10233F", "EDF3FB", "FFFFFF"))
    pr = Presentation()
    pr.slide_width, pr.slide_height = In(13.333), In(7.5)
    layout = pr.slide_layouts[5]                       # Title Only
    for lay in (pr.slide_layouts[5], pr.slide_layouts[0]):
        for sh in list(lay.placeholders):
            if sh.placeholder_format.type in (13, 15, 16):   # slide number, footer, date
                sh._element.getparent().remove(sh._element)
    t = layout.placeholders[0]
    t.left, t.top, t.width, t.height = In(0.6), In(0.4), In(12.1), In(1.0)

    def text(sl, x, y, w, h, paras, size=18, color=INK, gap=8, anchor=None):
        tf = sl.shapes.add_textbox(In(x), In(y), In(w), In(h)).text_frame
        fill(tf, paras, size, color, gap)
        if anchor:
            tf.vertical_anchor = anchor
        return tf

    def fill(tf, paras, size, color, gap=8):
        tf.word_wrap = True
        for i, body in enumerate([paras] if isinstance(paras, str) else paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = P(gap)
            for j, part in enumerate(body.split("**")):
                if part:
                    r = p.add_run(); r.text = part; r.font.size = P(size); r.font.bold = bool(j % 2)
                    r.font.color.rgb = color; r.font.name = "Calibri"

    def slide(title, notes):
        sl = pr.slides.add_slide(layout)
        tf = sl.shapes.title.text_frame
        fill(tf, f"**{title}**", 32, INK)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.paragraphs[0].alignment = 1
        text(sl, 0.6, 6.95, 12.1, 0.4, "Simulated data, not real campaign results", 11, GREY)
        sl.notes_slide.notes_text_frame.text = notes
        return sl

    def card(sl, x, y, w, h, head, body, dark=False):
        sh = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, In(x), In(y), In(w), In(h))
        sh.adjustments[0] = 0.04
        sh.fill.solid(); sh.fill.fore_color.rgb = DARK if dark else PALE
        sh.line.fill.background(); sh.shadow.inherit = False
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = In(0.25); tf.margin_top = tf.margin_bottom = In(0.18)
        tf.vertical_anchor = MSO_ANCHOR.TOP
        fill(tf, [f"**{head}**", *([body] if isinstance(body, str) else body)], 20, WHITE if dark else INK)
        for p in tf.paragraphs:
            p.alignment = 1
        tf.paragraphs[0].runs[0].font.size = P(22)

    def picture(sl, name, x, y, w, alt):
        sl.shapes.add_picture(str(CH / name), In(x), In(y), width=In(w))._element.nvPicPr.cNvPr.set("descr", alt)

    def bars(sl, x, y, w, h, cats, series, fmt, kind=XL_CHART_TYPE.COLUMN_CLUSTERED, point_colors=None, colors=()):
        cd = CategoryChartData(); cd.categories = cats
        for n, v in series:
            cd.add_series(n, v)
        ch = sl.shapes.add_chart(kind, In(x), In(y), In(w), In(h), cd).chart
        ch.font.size, ch.font.name, ch.font.color.rgb = P(14), "Calibri", GREY
        ch.has_title = False
        ch.has_legend = len(series) > 1
        if ch.has_legend:
            ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
        ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False; ch.value_axis.minimum_scale = 0
        ch.category_axis.format.line.color.rgb = PRGB.from_string("C2C2C2")
        plot = ch.plots[0]; plot.gap_width = 60; plot.has_data_labels = True
        plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
        plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        plot.data_labels.font.size = P(14)
        for i, s in enumerate(plot.series):
            s.format.fill.solid(); s.format.fill.fore_color.rgb = PRGB.from_string(colors[i] if colors else "257DE0")
            for j, col in enumerate(point_colors or []):
                s.points[j].format.fill.solid(); s.points[j].format.fill.fore_color.rgb = PRGB.from_string(col)
        if kind == XL_CHART_TYPE.BAR_CLUSTERED:
            ch.category_axis.reverse_order = True

    s = pr.slides.add_slide(pr.slide_layouts[0])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = DARK
    a, b = s.shapes.title, s.placeholders[1]
    a.left, a.top, a.width, a.height = In(0.9), In(2.0), In(11.5), In(1.8)
    b.left, b.top, b.width, b.height = In(0.9), In(4.0), In(11.5), In(1.4)
    fill(a.text_frame, "**AI-Based Advertisement Selection System**", 44, WHITE); a.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM
    fill(b.text_frame, ["Learning which ad to show, in a simulated environment", "Machine learning internship project 13 | Big Bucks Innovation"], 20, PRGB.from_string("CFDDF2"))
    for tf in (a.text_frame, b.text_frame):
        for p in tf.paragraphs:
            p.alignment = 1
    s.notes_slide.notes_text_frame.text = "Introduce the team. Say up front that every click in this project is simulated."

    s = slide("Every ad choice is a trade-off between learning and earning",
              "Click rates are unknown at the start. Showing one ad teaches us nothing about the rest; testing all of them equally wastes rounds.")
    card(s, 0.6, 1.7, 3.85, 3.0, "Exploit", "Show the ad that looks best so far. Risk: it may only look best because of early luck.")
    card(s, 4.74, 1.7, 3.85, 3.0, "Explore", "Show another ad to learn more about it. Cost: a weaker ad uses up the round.")
    card(s, 8.88, 1.7, 3.85, 3.0, "Regret", "Expected clicks lost by not always showing the best ad. Lower is better.", dark=True)
    text(s, 0.6, 5.1, 12.1, 1.5, "This is a **multi-armed bandit**, not click prediction: there are no viewer features, and the agent sees the outcome only of the ad it shows.", 20)

    s = slide("The supplied log favoured the weakest ad",
              f"20 experiments of 250 rounds. The logged agent got {clicks} clicks; random selection would expect about {rand_exp:.0f}. We use the true CTRs to configure our simulator, because the log cannot say what other ads would have done.")
    bars(s, 0.6, 1.6, 7.4, 5.1, [f"Ad {i}" for i in ads.index], [("Share of rounds", (ads.n / len(log)).tolist()), ("Simulated true CTR", ads.true.tolist())],
         "0.0%", colors=("257DE0", "F47230"))
    card(s, 8.4, 1.7, 4.33, 2.1, f"{clicks} clicks in 5,000 rounds", f"Random selection would expect about {rand_exp:.0f}; always the best ad, {best_exp:.0f}.", dark=True)
    card(s, 8.4, 4.1, 4.33, 2.4, "250 rounds is too short", "By observed clicks, ad 2 looks slightly better than ad 3. In truth ad 3 is best.")

    s = slide("We compared three learners with two baselines", "Explain each rule in one sentence. Test-then-commit is what a simple A/B test followed by a permanent choice looks like.")
    data = [("Strategy", "How it chooses", "Setting"),
            ("Epsilon-greedy", "Current leader, or a random ad with probability epsilon", f"epsilon = {eps}"),
            ("UCB", "Highest estimate plus a bonus for rarely shown ads", f"c = {c}"),
            ("Thompson sampling", "Draws a plausible CTR for each ad, shows the highest", "None to tune"),
            ("Test-then-commit (baseline)", "Tests every ad equally, then keeps the leader", f"{trials} trials per ad"),
            ("Random (baseline)", "Ignores results", "None")]
    tb = s.shapes.add_table(6, 3, In(0.6), In(1.7), In(12.1), In(4.2)).table
    for j, w in enumerate((3.6, 6.0, 2.5)):
        tb.columns[j].width = In(w)
    for i, r in enumerate(data):
        for j, v in enumerate(r):
            cell = tb.cell(i, j); cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid(); cell.fill.fore_color.rgb = DARK if i == 0 else (PALE if i % 2 else WHITE)
            fill(cell.text_frame, f"**{v}**" if i == 0 or j == 0 else v, 17, WHITE if i == 0 else INK, 0)

    s = slide("Settings were chosen and tested on different seeds", "This is our equivalent of a train/test split. The same seed gives every strategy the same click draws, so comparisons are paired.")
    for x, h, body in ((0.6, "1. Tune", "200 seeds, 2,000 rounds. Eight values for each setting."), (4.74, "2. Freeze", f"epsilon = {eps}, c = {c}, {trials} trials per ad."),
                       (8.88, "3. Test", "200 new seeds, 2,000 and 10,000 rounds, four scenarios.")):
        card(s, x, 1.6, 3.85, 1.65, h, body, dark=x > 8)
    picture(s, "tuning.png", 1.9, 3.5, 9.5, "Tuning regret for epsilon, c and trials per ad")

    s = slide("Tuned UCB lost the fewest clicks over 2,000 rounds",
              "95% intervals: " + "; ".join(f"{n} {pm(n, 2000)}" for n in ORDER) + ".")
    order = ["UCB", "Epsilon-greedy", "Thompson sampling", "Test-then-commit", "Random"]
    bars(s, 0.6, 1.8, 7.6, 4.9, order, [("Regret", [row(n, 2000).regret for n in order])], "0.0", XL_CHART_TYPE.BAR_CLUSTERED,
         [COLORS[n][1:].upper() for n in order])
    text(s, 0.6, 1.4, 7.6, 0.4, "Regret: expected clicks lost (mean of 200 seeds)", 14, GREY)
    card(s, 8.6, 1.7, 4.13, 2.2, "All learners beat random", f"They lost {row('UCB', 2000).regret:.0f} to {row('Thompson sampling', 2000).regret:.0f} expected clicks. Random lost {row('Random', 2000).regret:.0f}.", dark=True)
    card(s, 8.6, 4.2, 4.13, 2.4, "The setting matters", f"With the textbook c = 1.41, UCB lost {row(TEXTBOOK, 2000).regret:.0f}, close to random.")

    s = slide("Over 10,000 rounds, Thompson sampling catches up",
              f"UCB's lead over Thompson sampling is {abs(ud()[0]):.1f} plus or minus {ud()[1]:.1f}, so we cannot call a winner.")
    picture(s, "regret.png", 0.6, 1.6, 8.0, "Cumulative regret over 10,000 rounds")
    card(s, 8.9, 1.7, 3.83, 2.2, "No clear winner", f"UCB leads by {abs(ud()[0]):.1f} ± {ud()[1]:.1f} expected clicks: within the margin of error.")
    card(s, 8.9, 4.2, 3.83, 2.4, "Thompson is more reliable", f"It found the best ad in {row('Thompson sampling', 10000).found_best_rate:.1%} of runs; UCB in {row('UCB', 10000).found_best_rate:.1%}.", dark=True)

    s = slide("Good strategies explore less as they learn", "The leader is the ad with the highest estimate at that moment. Test-then-commit is stubborn rather than exploring: it keeps its pick even when the estimate falls.")
    picture(s, "exploration.png", 0.6, 1.6, 8.0, "Share of rounds not showing the current leader")
    text(s, 8.9, 1.7, 3.83, 4.9, ["**Thompson sampling** explores heavily, then tapers off.", "**Epsilon-greedy** never slows down, so it keeps paying for tests.",
                                  "**Tuned UCB** explores little: cheap on average, but some runs settle on the wrong ad.",
                                  "**Test-then-commit** misses the leader because it never reconsiders."], 18, gap=14)

    s = slide("The ranking depends on the problem", "Settings were not re-tuned for these scenarios. Regret after 2,000 rounds; note the different scales.")
    picture(s, "scenarios.png", 0.6, 1.5, 12.1, "Regret by strategy in four scenarios")
    text(s, 0.6, 5.35, 12.1, 1.5, ["**Near tie:** the learners cannot be told apart, and a wrong choice costs little.",
                                   "**Many ads:** Thompson sampling spends much of the run testing 15 ads and falls behind."], 18)

    s = slide("These results do not predict a real campaign", "This slide answers the brief's requirement directly: simulated probabilities do not establish real performance.")
    for i, (h, body) in enumerate((("CTRs were invented", "The dataset's author set them. Nobody measured them."), ("CTRs never change", "Real ones shift with season, competition and ad fatigue."),
                                   ("All viewers are identical", "There are no audience or page features."), ("A click is not a sale", "Cost, revenue and accidental clicks are ignored."))):
        card(s, 0.6 + 6.2 * (i % 2), 1.6 + 2.0 * (i // 2), 5.9, 1.7, h, body)
    text(s, 0.6, 5.7, 12.1, 1.1, "Before real use: a controlled live test with a random holdout group, consent and data protection, content rules and fairness checks.", 18)

    s = slide("What to use, and what comes next", "Switch to the live demo here. Steps are in reports/DEMO_SCRIPT.md.")
    card(s, 0.6, 1.7, 5.9, 2.2, "Short runs, known CTR range", f"Tuned UCB: lowest regret over 2,000 rounds on the dataset ads.")
    card(s, 6.8, 1.7, 5.9, 2.2, "No chance to tune, or long runs", "Thompson sampling: no setting to tune, and reliable over time.")
    card(s, 0.6, 4.2, 12.1, 2.3, "Next steps", ["Let CTRs change over time.", "Add viewer features with a contextual bandit.", "Reward conversions or revenue instead of clicks."], dark=True)
    pr.core_properties.title, pr.core_properties.author = "AI-Based Advertisement Selection System", ""
    pr.save(OUT / "Presentation.pptx")


def ud():
    return diff("UCB", 10000)


if __name__ == "__main__":
    readme(); report(); slides()
    print("Built README table, report and slides.")
