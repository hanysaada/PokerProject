"""
Generates the SHORT project proposal (approx. 5-7 pages) for the Adaptive Poker
Agent. Content is derived strictly from AI_Poker_Design_Document_v3.pdf, which
remains the detailed technical design document. Figures 1 and 3 are taken
directly from Version 3.
"""

import os

import fitz  # PyMuPDF, used only to copy the two figures out of Version 3
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem,
                                Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.join(HERE, "AI_Poker_Design_Document_v3.pdf")
OUT = os.path.join(HERE, "AI_Poker_Project_Proposal.pdf")
FIG_DIR = os.path.join(HERE, "proposal_figures")

NAVY = colors.HexColor("#1F3864")
HEAD_BG = colors.HexColor("#DCE4F0")
GRID = colors.HexColor("#9AA5B8")
NOTE_BG = colors.HexColor("#FDF3E1")
NOTE_BORDER = colors.HexColor("#E8C27A")
CODE_BG = colors.HexColor("#F2F4F8")


def extract_figures():
    """Copy Figure 1 (architecture) and Figure 3 (learning curve) from V3."""
    os.makedirs(FIG_DIR, exist_ok=True)
    doc = fitz.open(V3)
    m = fitz.Matrix(4, 4)
    fig1 = os.path.join(FIG_DIR, "fig_architecture.png")
    fig3 = os.path.join(FIG_DIR, "fig_learning_curve.png")
    doc[2].get_pixmap(matrix=m, clip=fitz.Rect(48, 198, 558, 456)).save(fig1)
    doc[12].get_pixmap(matrix=m, clip=fitz.Rect(91, 316, 504, 523)).save(fig3)
    return fig1, fig3


# ---------------------------------------------------------------- styles
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=13.4,
                      alignment=TA_JUSTIFY, spaceAfter=5)
H1 = ParagraphStyle("h1", fontName="Helvetica", fontSize=14.5, leading=18,
                    textColor=NAVY, spaceBefore=9, spaceAfter=5,
                    keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="Helvetica", fontSize=11.5, leading=14,
                    textColor=NAVY, spaceBefore=5, spaceAfter=3,
                    keepWithNext=1)
CELL = ParagraphStyle("cell", fontName="Helvetica", fontSize=8.8, leading=11)
CELL_C = ParagraphStyle("cellc", parent=CELL, alignment=TA_CENTER)
CAPTION = ParagraphStyle("cap", fontName="Helvetica", fontSize=8.5,
                         leading=10.5, textColor=colors.HexColor("#555555"),
                         alignment=TA_CENTER, spaceBefore=2, spaceAfter=8)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=8.6, leading=11)


def p(text):
    return Paragraph(text, BODY)


def h1(text):
    return Paragraph(text, H1)


def h2(text):
    return Paragraph(text, H2)


def bullets(items):
    return ListFlowable(
        [ListItem(Paragraph(t, BODY), leftIndent=12) for t in items],
        bulletType="bullet", bulletFontSize=9, leftIndent=12, start="\u2022")


def numbered(items):
    return ListFlowable(
        [ListItem(Paragraph(t, BODY), leftIndent=14) for t in items],
        bulletType="1", bulletFontSize=9.5, leftIndent=14)


def code(text):
    t = Table([[Preformatted(text, CODE)]], colWidths=[17 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return KeepTogether([t, Spacer(1, 6)])


def note(text):
    t = Table([[Paragraph(text, BODY)]], colWidths=[17 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NOTE_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, NOTE_BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
    ]))
    return KeepTogether([t, Spacer(1, 6)])


def table(rows, widths, center_cols=()):
    data = []
    for r, row in enumerate(rows):
        cells = []
        for c, val in enumerate(row):
            style = CELL_C if (r == 0 or c in center_cols) else CELL
            cells.append(Paragraph(val, style))
        data.append(cells)
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEAD_BG),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return KeepTogether([t, Spacer(1, 7)])


def figure(path, width_cm, caption):
    probe = Image(path)
    ratio = probe.imageHeight / probe.imageWidth
    img = Image(path, width=width_cm * cm, height=width_cm * cm * ratio)
    return KeepTogether([img, Paragraph(caption, CAPTION)])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------- content
def build():
    fig1, fig3 = extract_figures()
    s = []

    # Title block (no separate cover page, to keep the proposal short)
    s += [
        Paragraph("Course 236502 - AI Project, Spring 2026 &nbsp;|&nbsp; "
                  "Technion - Israel Institute of Technology",
                  ParagraphStyle("t0", parent=CAPTION, fontSize=9.5)),
        Spacer(1, 4),
        Paragraph("Adaptive Poker Agent - Project Proposal",
                  ParagraphStyle("t1", fontName="Helvetica", fontSize=21,
                                 leading=26, textColor=NAVY,
                                 alignment=TA_CENTER)),
        Paragraph("Heads-Up Texas Hold'em: Opponent Modeling, Monte Carlo "
                  "Estimation, and Expectimax Decisions",
                  ParagraphStyle("t2", fontName="Helvetica", fontSize=11,
                                 leading=15, alignment=TA_CENTER,
                                 spaceBefore=4)),
        Paragraph("Hany Saada - 213932908 &nbsp;&nbsp;|&nbsp;&nbsp; "
                  "Mohammad Zahalka - 214498735",
                  ParagraphStyle("t3", parent=CAPTION, fontSize=9.5,
                                 spaceBefore=6, spaceAfter=4)),
        Spacer(1, 4),
    ]

    # 1 -----------------------------------------------------------------
    s.append(h1("1. Problem and Research Question"))
    s.append(p(
        "We study Heads-Up (two-player) Texas Hold'em. Each player receives 2 "
        "private hole cards; 5 shared community cards are revealed over four "
        "betting rounds (pre-flop, flop, turn, river). On each turn a player "
        "may Fold, Check/Call, or Bet/Raise. We use fixed blinds, a fixed raise "
        "size and a limit on the number of raises per round, which keeps the "
        "decision tree small while keeping the strategic structure of the game. "
        "Every hand starts from the same fresh stacks, so each hand's chip "
        "result is a separate, comparable sample."))
    s.append(p(
        "Poker is a game of <b>hidden information</b>: the agent never sees the "
        "opponent's cards until showdown (if at all), and does not know the "
        "cards still to come. The only clue is <i>how</i> the opponent bets - "
        "and a raise from a cautious player means something very different "
        "from a raise by a player who raises all the time."))
    s.append(p("<b>Main research question:</b> can an agent that models its "
               "opponent's behavior outperform an agent that ignores it? "
               "We split it into two questions, each answered by one core "
               "experiment (Section 7):"))
    s.append(bullets([
        "<b>Question A (comparison, Experiment 1):</b> after a fixed amount of "
        "experience, does modeling the opponent give better results than "
        "non-adaptive approaches (worst-case/minimax, and Expectimax with a "
        "generic model)?",
        "<b>Question B (learning, Experiment 2):</b> as the agent observes more "
        "hands against one specific opponent, does it get better at playing "
        "against that opponent?",
    ]))
    s.append(p(
        "We expect both answers to be 'yes', but these are hypotheses to be "
        "tested; negative results are reported in the same way as positive "
        "ones. The project combines adversarial search (Expectimax), "
        "probabilistic reasoning (Monte Carlo estimation, Bayesian hand "
        "reading) and learning from data (estimating the opponent model)."))

    # 2 -----------------------------------------------------------------
    s.append(h1("2. System Overview"))
    s.append(p(
        "On each turn the agent assigns every legal action an Expected Value "
        "(EV) - the average number of chips it expects to win - and plays the "
        "action with the highest EV. Everything else in the system exists to "
        "estimate those EVs well despite the hidden information. Figure 1 "
        "(below) shows one full cycle: a decision (left column, then right column "
        "upward) followed by the learning step after the hand. The opponent "
        "model P_learned in the middle is the only part that changes from "
        "hand to hand."))
    s.append(p(
        "<b>Core idea.</b> A worst-case/minimax baseline assumes the opponent "
        "always picks the response that is worst for us; it cannot exploit "
        "predictable habits and plays <i>not to lose</i>. Our agent replaces "
        "the worst case with an <i>average</i> over the opponent's modeled "
        "behavior and plays <i>to win</i>. Adaptive behaviors (bluffing more "
        "against tight players, not bluffing a calling station) are not "
        "hand-coded; they follow from the EV computation once the opponent is "
        "modeled. Precisely, the method is an Expectimax best response to a "
        "learned probabilistic opponent model (a single best estimate), not "
        "the full Bayesian treatment of Bayes' Bluff [2]."))

    s.append(figure(
        fig1, 15.0,
        "Figure 1. System architecture. Solid arrows: order of steps. Dashed "
        "arrows: where the opponent model is used. Purple arrow: the learning "
        "step after each hand (switched off during evaluation games)."))

    # 3 -----------------------------------------------------------------
    s.append(h1("3. Hand-Strength Buckets"))
    s.append(p(
        "To learn and use an opponent model, a concrete hand is mapped to one "
        "of five strength buckets per street: <b>Very Weak (VW), Weak (W), "
        "Medium (M), Strong (S), Very Strong (VS)</b>. A hand's strength on a "
        "street is its equity against a uniformly random opponent hand (with "
        "the remaining board random), using only the cards visible on that "
        "street; the bucket limits are that street's quintiles, computed once "
        "from a calibration sample. The same hand can therefore belong to "
        "different buckets on different streets."))
    s.append(p(
        "Buckets are needed because the opponent's behavior cannot be learned "
        "separately for every one of the 1,326 possible hole-card pairs from "
        "about 1,000 hands. Five buckets balance detail (a medium hand that "
        "calls is distinguished from a monster that raises) against having "
        "enough observations per bucket. Buckets depend only on the cards, "
        "never on P_learned, so they do not drift while we learn. The "
        "simulated opponents use the same buckets, so P_learned and P_true "
        "are defined on the same space and can be compared directly."))

    # 4 -----------------------------------------------------------------
    s.append(h1("4. Three Opponent Models - Kept Strictly Apart"))
    s.append(p(
        "All three models have the same shape - for each strength bucket and "
        "situation they give a probability for each legal action - but they "
        "play different roles and are never mixed up:"))
    s.append(table([
        ["Model", "What it is", "Who can see it", "Does it change?"],
        ["<b>P_true</b>",
         "The fixed, hidden strategy the simulated opponent uses to choose "
         "its actions.",
         "Only the simulator, the perfect-model reference agent and the "
         "measurement code. <b>Never the learning agent.</b>",
         "No - fixed for the whole experiment."],
        ["<b>P_default</b>",
         "Generic model of 'any opponent', used before anything is known "
         "about a particular opponent. Same for every opponent.",
         "Our agent.", "No - written once, before any experiment."],
        ["<b>P_learned</b>",
         "Our agent's current estimate of P_true for this specific opponent, "
         "built from P_default plus the observed hands.",
         "Our agent.",
         "Yes - after every learning hand; never during evaluation."],
    ], [2.4, 5.6, 5.2, 3.8]))
    s.append(note(
        "<b>P_true is never available to the learning agent.</b> The agent "
        "receives only the opponent's actions and any cards shown at showdown. "
        "Before the first hand P_learned = P_default, and from then on it "
        "changes only through observed hands."))
    s.append(p(
        "<b>P_default</b> encodes a single piece of general poker knowledge: "
        "the stronger the hand, the less it folds and the more it bets and "
        "raises. It depends only on the bucket and on whether a bet is faced; "
        "it is not fitted to any of the test opponents and never tuned on test "
        "results. It is also the model used by the generic Expectimax "
        "baseline, so before any hands are observed our agent is exactly the "
        "generic baseline - any later difference comes from learning. Example "
        "(facing a bet, Fold / Call / Raise %):"))
    s.append(table([
        ["Bucket", "VW", "W", "M", "S", "VS"],
        ["P_default, facing a bet", "65 / 31 / 4", "45 / 49 / 6",
         "20 / 68 / 12", "5 / 62 / 33", "1 / 44 / 55"],
    ], [4.5, 2.5, 2.5, 2.5, 2.5, 2.5], center_cols=(1, 2, 3, 4, 5)))

    # 5 -----------------------------------------------------------------
    s.append(h1("5. Simulated Opponents (P_true)"))
    s.append(p(
        "The test opponents choose actions <i>randomly from fixed "
        "probabilities</i> (their P_true), not by deterministic rules, so our "
        "agent has to estimate the probabilities from what it sees - exactly "
        "the learning problem we want to study. They never change and never "
        "adapt to our agent; each has its own random seed, so every run is "
        "reproducible. We use four classic styles along the tight/loose and "
        "passive/aggressive axes:"))
    s.append(table([
        ["", "Passive", "Aggressive"],
        ["<b>Tight</b>", "Nit - waits for strong hands", "TAG - Tight-Aggressive"],
        ["<b>Loose</b>", "Calling Station - plays many hands, calls",
         "LAG - Loose-Aggressive"],
    ], [3, 7, 7], center_cols=(1, 2)))
    s.append(p(
        "Each style is generated from two numbers per bucket k: c(k), the "
        "chance of staying in when facing a bet (tight vs loose), and r(k), "
        "the chance of raising rather than calling (passive vs aggressive), "
        "giving Fold = 1 - c(k), Call = c(k)(1 - r(k)), Raise = c(k) r(k). The "
        "situation depends only on whether a bet is faced, whether there was "
        "already a raise this round, and whether it is the river. For example, "
        "facing a bet with a Medium hand, a Nit folds 35% of the time but a "
        "Calling Station only 10% - a difference P_default does not know about "
        "and the agent must discover."))

    # 6 -----------------------------------------------------------------
    s.append(h1("6. Learning and Using the Opponent Model"))
    s.append(h2("6.1 What is learned"))
    s.append(p(
        "The agent learns the table <b>P_learned(action | strength bucket, "
        "situation)</b>. The situation uses the same three features as the "
        "simulator, giving 5 situations ('nobody has bet', and 'facing a bet' "
        "split by earlier raise yes/no and river yes/no) and 25 rows in total. "
        "Each row is a distribution over the legal actions only. <b>Every "
        "opponent decision is one observation</b> in the row of its own "
        "situation - a single hand typically yields several observations."))
    s.append(h2("6.2 Prior and update rule"))
    s.append(p(
        "P_default is never switched off: we treat it as if we had already "
        "watched alpha imaginary actions played according to P_default "
        "(a Dirichlet prior), and add the real counts on top:"))
    s.append(code(
        "                alpha * P_default(a) + n(a)          n(a) = times action a was observed\n"
        "P_learned(a) = -----------------------------         N    = all observations in this row\n"
        "                       alpha + N\n"
        "\n"
        "             = w * (observed frequency of a) + (1 - w) * P_default(a)\n"
        "               with  w = N / (alpha + N)"))
    s.append(p(
        "With no data P_learned = P_default; as N grows the observed "
        "frequencies dominate. alpha is a tuning parameter chosen on separate "
        "development opponents and frozen before the final experiments."))
    s.append(h2("6.3 Hard and soft updates"))
    s.append(bullets([
        "<b>HARD update</b> - cards revealed at showdown: we know the "
        "opponent's real bucket at each of their decisions, so we add 1 to "
        "that bucket's count.",
        "<b>SOFT update</b> - cards never shown (someone folded): we split the "
        "single observation across the five buckets according to the current "
        "weighted opponent range, i.e. how likely each bucket is given "
        "everything the opponent did in the hand. Hidden hands are therefore "
        "still used rather than thrown away (a simplified version of the idea "
        "in Bayes' Bluff [2]).",
    ]))
    s.append(code(
        "hard:  count[ real_bucket, action, situation ] += 1\n"
        "soft:  count[ k, action, situation ]           += P(bucket = k | what we saw in the hand)\n"
        "                                                  for each bucket k (weights sum to 1)"))
    s.append(p(
        "The soft weights are computed with P_learned as it was before the "
        "hand, and each opponent decision adds exactly 1 observation in total. "
        "Since players who fold never show their cards, fold probabilities "
        "are learned only through soft updates."))

    s.append(h2("6.4 Decision making"))
    s.append(p(
        "<b>Hand reading.</b> The agent keeps a probability b(h) for every "
        "possible opponent hole-card pair h (pairs clashing with visible cards "
        "get 0). After each opponent action it applies Bayes' rule: b(h) is "
        "reweighted by P_learned(action | bucket(h), situation) and "
        "normalized. This weighted range is the agent's belief about the "
        "opponent's cards."))
    s.append(p(
        "<b>Monte Carlo.</b> We use Monte Carlo sampling to estimate our "
        "equity (probability of winning) against the current weighted opponent "
        "range: repeatedly sample an opponent hand from b(h), deal the "
        "remaining board at random, and compare hands."))
    s.append(p(
        "<b>Expectimax.</b> The EV of each of our actions is computed by "
        "depth-limited Expectimax, where opponent nodes average over the "
        "responses predicted by the model, P(r) = sum over h of b(h) * "
        "P_learned(r | bucket(h), situation):"))
    s.append(code(
        "our decision:        V(s) = max over our actions a of  V(s, a)\n"
        "opponent decision:   V(s) = sum over responses r of  P_model(r | s) * V(s, r)\n"
        "new board card:      V(s) = average over cards c of  V(s, c)\n"
        "hand over:           exact chip result from the game engine (fold / showdown)\n"
        "depth reached:       Monte Carlo estimate using this branch's range"))
    s.append(p(
        "The search runs to the end of the current betting round, after which "
        "Monte Carlo estimates the value. P_model is the only thing that "
        "differs between the compared agents: P_default (generic baseline), "
        "P_learned (our agent) or P_true (reference); the worst-case baseline "
        "takes the minimum at opponent nodes instead of the average."))
    s.append(p(
        "<b>Branch-specific ranges.</b> The range of an opponent who calls is "
        "not the range of an opponent who raises. For each predicted response "
        "r, the range is reweighted before Monte Carlo is run again in that "
        "branch:"))
    s.append(code(
        "b_r(h)  is proportional to  b(h) * P_learned(r | bucket(h), situation after our action)\n"
        "  =>  b_call(h)  !=  b_raise(h)      (different win chances per branch)"))
    s.append(p(
        "Without this step the agent would overestimate its chances after "
        "being called and could pick the wrong action. After the hand "
        "(learning hands only) the observations are added with hard or soft "
        "updates and P_learned is recomputed."))

    # 7 -----------------------------------------------------------------
    s.append(h1("7. Experimental Plan"))
    s.append(p(
        "Experiments 1 and 2 are the core of the project. Shared setup:"))
    s.append(bullets([
        "<b>Fixed evaluation deals E</b> (cards and opponent seeds), created "
        "once and <b>never used for learning</b>. The same deals are used at "
        "every test point, in every run and for every agent; each deal is "
        "played twice with seats swapped to cancel card luck.",
        "<b>Repeated runs:</b> what the agent learns depends on which learning "
        "cards it saw, so the learning process is repeated R = 10 times with "
        "different learning seeds; we report means with 95% bootstrap "
        "confidence intervals.",
        "<b>No tuning on test data:</b> alpha, the Monte Carlo sample count and "
        "the number of evaluation hands are chosen on development opponents "
        "and frozen before the final runs.",
    ]))

    s.append(h2("7.1 Experiment 1 - Does opponent modeling help? (Question A)"))
    s.append(p(
        "Four agents use the same Monte Carlo + Expectimax engine and differ "
        "<b>only</b> in how they treat the opponent's turns. Each plays each "
        "of the four opponent types on the same evaluation deals."))
    s.append(table([
        ["Agent", "Opponent turns handled with", "Role"],
        ["(a) Worst-case / minimax", "the response worst for us",
         "Non-adaptive baseline"],
        ["(b) Generic Expectimax", "P_default",
         "Non-adaptive baseline ('a generic player')"],
        ["(c) Adaptive Expectimax (ours)",
         "P_learned after 1,000 learning hands against this opponent, then "
         "frozen", "The method being tested"],
        ["(d) Perfect-opponent-model reference", "P_true",
         "Reference only - not a competitor"],
    ], [5.2, 6.6, 5.2]))
    s.append(p(
        "<b>Primary metric: average chips won per hand.</b> The reference "
        "agent (d) shows how well our architecture performs when opponent "
        "modeling is perfect; it is not optimal poker and not a strict upper "
        "bound. Hypothesis H1: reference &gt;= adaptive &gt; generic &gt; "
        "worst-case. Question A is answered 'yes' for an opponent if the "
        "adaptive agent beats both the generic and the worst-case agent with "
        "95% confidence intervals of the differences entirely above 0."))

    s.append(h2("7.2 Experiment 2 - Learning curve (Question B)"))
    s.append(p(
        "At <b>0, 100, 200, ..., 1,000</b> observed learning hands we copy "
        "and <b>freeze</b> the current P_learned and evaluate the frozen copy "
        "on the same evaluation deals E. The frozen copy still reads hands "
        "during play but learns nothing, and no evaluation hand is ever "
        "added to the counts. Learning then continues from the original "
        "P_learned. The 0-hands point is exactly agent (b) and the 1,000-hands "
        "point is agent (c), so the two experiments agree."))
    s.append(p(
        "We evaluate frozen copies on fixed deals instead of summing the "
        "winnings during learning, because the running total mixes in hands "
        "played when the agent knew less, compares blocks dealt different "
        "cards, and uses the same hands for learning and measuring. The "
        "headline curve is against the Calling Station (chosen in advance: "
        "P_default expects too many folds from it, so there is clear room to "
        "learn); the other three types are run if time permits. Question B "
        "is answered 'yes' if performance at 1,000 hands exceeds performance "
        "at 0 hands with the 95% confidence interval of the difference "
        "entirely above 0. As a diagnostic we also report the distance "
        "between P_learned and P_true, to check whether the model itself "
        "approaches the truth."))

    s.append(figure(
        fig3, 11.5,
        "Figure 2. Illustrative expected behavior - <b>not results</b>. "
        "X-axis: number of opponent hands observed; Y-axis: average chips "
        "won per hand by the frozen agent on E (mean of R runs, 95% band). "
        "Flat lines: worst-case, generic and perfect-model reference."))

    # 8 -----------------------------------------------------------------
    s.append(h1("8. Implementation Plan"))
    s.append(p(
        "We build the core components in the following order; anything "
        "beyond them starts only after Experiments 1 and 2 have produced "
        "results. Language: Python (standard library + numpy, matplotlib for "
        "plots); all algorithms are written by us."))
    s.append(table([
        ["#", "Component", "Contents"],
        ["1", "Poker engine",
         "Heads-up rules, blinds, fixed raises with a limit, showdown, fresh "
         "stacks, chip bookkeeping, seeded dealing"],
        ["2", "Hand evaluator + buckets",
         "Best 5 of 7 cards; equity-based strength buckets per street"],
        ["3", "Simulated opponents",
         "Nit, TAG, Calling Station, LAG from one parameterized P_true table"],
        ["4", "P_default", "The fixed generic opponent table"],
        ["5", "P_learned updates",
         "25-row counts, alpha prior formula, hard and soft updates, "
         "copy/freeze"],
        ["6", "Monte Carlo", "Equity against a weighted opponent range"],
        ["7", "Expectimax",
         "Search to end of round, branch-specific ranges, pluggable model "
         "(P_default / P_learned / P_true / worst-case)"],
        ["8", "Experiment 1", "Four agents x four opponents on the evaluation deals"],
        ["9", "Experiment 2",
         "Learning schedule, frozen test points, R runs, bootstrap intervals, "
         "plots"],
    ], [0.8, 4.2, 12.0], center_cols=(0,)))
    s.append(p(
        "Out of scope: CFR/equilibrium solving, neural networks, deep "
        "reinforcement learning, variable bet sizes and more than two "
        "players."))

    # 9 -----------------------------------------------------------------
    s.append(h1("References"))
    refs = [
        "D. Billings, A. Davidson, J. Schaeffer, D. Szafron. The Challenge of "
        "Poker. Artificial Intelligence 134 (2002).",
        "F. Southey, M. Bowling, B. Larson, C. Piccione, N. Burch, D. Billings, "
        "C. Rayner. Bayes' Bluff: Opponent Modelling in Poker. UAI 2005.",
        "D. Billings et al. Approximating Game-Theoretic Optimal Strategies "
        "for Full-scale Poker. IJCAI 2003.",
        "D. Billings et al. Game Tree Search with Adaptation in Stochastic "
        "Imperfect-Information Games. Computers and Games 2004.",
        "B. Hoehn, F. Southey, R. Holte, V. Bulitko. Effective Short-Term "
        "Opponent Exploitation in Simplified Poker. AAAI 2005.",
    ]
    s.append(ListFlowable(
        [ListItem(Paragraph(r, BODY), leftIndent=18) for r in refs],
        bulletType="1", bulletFormat="[%s]", bulletFontSize=9.5,
        leftIndent=18))

    doc = SimpleDocTemplate(
        OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.8 * cm, bottomMargin=2 * cm,
        title="Adaptive Poker Agent - Project Proposal",
        author="Hany Saada, Mohammad Zahalka")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
