"""Picture explainer: how the agent decides and learns, one idea per slide.
Run: python3 docs/explainer/make_explainer.py  ->  docs/explainer/slides/*.png, explainer.mp4, explainer.pdf
Numbers are the project's own (demo_range output, V3 worked example, core results)."""

import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "slides")
os.makedirs(OUT, exist_ok=True)

SURFACE, INK, INK2, MUTED, LINE = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#d9d8d3"
# categorical slots 1-3 (validated all-pairs; aqua < 3:1 -> always direct-labelled)
FOLD, CALL, RAISE = "#2a78d6", "#eb6834", "#1baf7a"
# ordinal blue ramp for the five strength buckets (validated, light -> dark)
BUCKET = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
BNAMES = ["Very weak", "Weak", "Medium", "Strong", "Very strong"]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": LINE,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def slide(n, step, title, subtitle):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=SURFACE)
    fig.text(0.05, 0.92, step, fontsize=15, color=INK2, weight="bold")
    fig.text(0.05, 0.85, title, fontsize=30, weight="bold")
    fig.text(0.05, 0.065, subtitle, fontsize=17, color=INK2, wrap=True)
    fig.text(0.95, 0.03, f"{n}/10", fontsize=11, color=MUTED, ha="right")
    return fig


def save(fig, n):
    fig.savefig(os.path.join(OUT, f"slide{n:02d}.png"), facecolor=SURFACE)
    plt.close(fig)


def card(ax, x, y, text, hidden=False, w=0.9, h=1.3):
    face = "#e7e6e1" if hidden else "white"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=face, ec=INK2, lw=1.5))
    red = any(s in text for s in "♥♦")
    ax.text(x + w / 2, y + h / 2, "?" if hidden else text, ha="center", va="center", fontsize=26,
            color=MUTED if hidden else ("#c0392b" if red else INK), weight="bold")


def clean(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def blank(fig, rect):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    return ax


# 1 - the problem
fig = slide(1, "THE PROBLEM", "Poker hides the opponent's cards",
            "The only clue about their cards is how they bet. Our agent has to guess — and the guess depends on who it plays.")
ax = blank(fig, [0.05, 0.16, 0.9, 0.62]); ax.set_xlim(0, 14); ax.set_ylim(0, 7)
ax.text(0.5, 6.4, "Opponent", fontsize=17, color=INK2); card(ax, 0.5, 4.9, "", True); card(ax, 1.6, 4.9, "", True)
ax.annotate("", xy=(2.7, 5.55), xytext=(4.0, 5.55), arrowprops=dict(arrowstyle="->", color=INK2, lw=2))
ax.text(4.2, 5.25, "They BET.  Strong hand… or a bluff?", fontsize=21, weight="bold")
ax.text(5.0, 3.85, "Board (shared, everyone sees it)", fontsize=17, color=INK2)
for i, c in enumerate(["K♥", "8♣", "3♦"]):
    card(ax, 5.0 + 1.1 * i, 2.35, c)
ax.text(0.5, 2.15, "Our agent", fontsize=17, color=INK2); card(ax, 0.5, 0.6, "A♠"); card(ax, 1.6, 0.6, "K♦")
save(fig, 1)

# 2 - buckets
fig = slide(2, "STEP 0 · BUCKETS", "Group hands by strength",
            "There are 1,326 possible hands — too many to learn one by one. We put each into one of 5 strength groups (buckets), and re-check on every new card.")
ax = blank(fig, [0.05, 0.2, 0.9, 0.56]); ax.set_xlim(0, 14); ax.set_ylim(0, 6)
for i, (c, nm) in enumerate(zip(BUCKET, BNAMES)):
    ax.add_patch(FancyBboxPatch((0.4 + 2.7 * i, 3.2), 2.4, 1.6, boxstyle="round,pad=0,rounding_size=0.15",
                                fc=c, ec="none"))
    ax.text(1.6 + 2.7 * i, 4.0, nm, ha="center", va="center", fontsize=17, color="white" if i >= 2 else INK,
            weight="bold")
ax.text(0.4, 2.55, "weaker  ←   chance to beat a random hand   →  stronger", fontsize=15, color=INK2)
ax.text(0.4, 1.3, "A♠K♦ before the flop:  Very strong", fontsize=17)
ax.text(0.4, 0.4, "A♠K♦ on a 9♣ 7♥ 2♦ board:  only Medium (it missed)", fontsize=17)
save(fig, 2)

# 3 - the opponent table
fig = slide(3, "THE MODEL", "A table: how does this player act with each bucket?",
            "Our agent's whole knowledge of the opponent is this table. It starts as a generic guess: stronger hands fold less and raise more.")
ax = fig.add_axes([0.2, 0.2, 0.62, 0.55]); clean(ax)
rows = [(0.65, 0.31, 0.04), (0.45, 0.49, 0.06), (0.20, 0.68, 0.12), (0.05, 0.62, 0.33), (0.01, 0.44, 0.55)]
for i, (f, c, r) in enumerate(rows):
    y = 4 - i
    for left, width, col in ((0, f, FOLD), (f, c, CALL), (f + c, r, RAISE)):
        ax.barh(y, width - 0.006, left=left, color=col, height=0.62)
    for left, width, lab in ((0, f, "fold"), (f, c, "call"), (f + c, r, "raise")):
        if width > 0.09:
            ax.text(left + width / 2, y, f"{lab} {width:.0%}", ha="center", va="center", fontsize=12, color="white",
                    weight="bold")
ax.set_yticks(range(5)); ax.set_yticklabels(BNAMES[::-1], fontsize=14)
ax.set_xticks([]); ax.set_xlim(0, 1); ax.spines["bottom"].set_visible(False); ax.spines["left"].set_visible(False)
ax.set_title("When facing a bet  (the generic starting table)", fontsize=15, color=INK2, loc="left")
save(fig, 3)

# 4 - hand reading
fig = slide(4, "STEP 1 · READ THEIR HAND", "Their bet makes strong hands more likely",
            "For every possible hand: how likely is THIS bet with it? Multiply and rescale (Bayes' rule). Strong hands bet more, so they gain weight.")
ax = fig.add_axes([0.08, 0.2, 0.84, 0.55]); clean(ax)
before, after = [24, 23, 16, 14, 23], [12, 9, 13, 22, 44]
x = range(5)
ax.bar([i - 0.2 for i in x], before, width=0.38, color="#cfcec9", label="before the bet")
ax.bar([i + 0.2 for i in x], after, width=0.38, color=BUCKET, label="after the bet")
for i in x:
    ax.text(i - 0.2, before[i] + 1, f"{before[i]}%", ha="center", fontsize=12, color=INK2)
    ax.text(i + 0.2, after[i] + 1, f"{after[i]}%", ha="center", fontsize=13, weight="bold")
ax.set_xticks(list(x)); ax.set_xticklabels(BNAMES, fontsize=14); ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.text(-0.45, 47, "grey = before they bet      blue = after they bet", fontsize=13, color=INK2)
ax.set_ylim(0, 52)
save(fig, 4)

# 5 - predict the reply
fig = slide(5, "STEP 2 · PREDICT THEIR REPLY", "If we raise, what will they do?",
            "Average the table over all the hands they might hold. This gives the chance of each reply.")
ax = fig.add_axes([0.2, 0.22, 0.6, 0.5]); clean(ax)
vals, labs, cols = [45, 40, 15], ["fold", "call", "re-raise"], [FOLD, CALL, RAISE]
ax.barh([2, 1, 0], vals, color=cols, height=0.6)
for y, v, lab in zip([2, 1, 0], vals, labs):
    ax.text(v + 1, y, f"{lab}  {v}%", va="center", fontsize=18, weight="bold")
ax.set_xlim(0, 70); ax.set_xticks([]); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_visible(False)
save(fig, 5)

# 6 - look ahead
fig = slide(6, "STEP 3 · LOOK AHEAD", "Add up what each action is worth",
            "For each reply: chips won or lost × its chance. After a call their hand is stronger, so our win chance drops (52% → 38%).")
ax = blank(fig, [0.04, 0.16, 0.92, 0.62]); ax.set_xlim(0, 16); ax.set_ylim(-0.6, 8)


def box(x, y, text, col=INK2, w=3.4, h=1.25, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc="white", ec=col, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=14, weight="bold" if bold else "normal")


def arrow(a, b, lab="", col=INK2):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=col, lw=1.8))
    if lab:
        ax.text((a[0] + b[0]) / 2 + 0.1, (a[1] + b[1]) / 2 + 0.15, lab, fontsize=13, color=INK2)


box(0.3, 3.4, "We face a bet\npot 20, call costs 8", bold=True)
box(5.0, 6.4, "FOLD\nworth 0")
box(5.0, 3.4, "CALL\n0.52 × 28 − 8 = +6.56")
box(5.0, 0.4, "RAISE  (costs 16)", RAISE, bold=True)
for y in (7.0, 4.0, 1.0):
    arrow((3.7, 4.0), (5.0, y))
box(10.2, 2.5, "they fold 45%:  +20", FOLD, w=5.4, h=1.0)
box(10.2, 1.1, "they call 40%:  0.38 × 44 − 16 = +0.72", CALL, w=5.4, h=1.0)
box(10.2, -0.3, "they re-raise 15%:  −7.8", RAISE, w=5.4, h=1.0)
for y in (3.0, 1.6, 0.2):
    arrow((8.4, 1.0), (10.2, y))
ax.text(10.2, 4.0, "0.45×20 + 0.40×0.72 + 0.15×(−7.8)\n= +8.12", fontsize=15, weight="bold")
save(fig, 6)

# 7 - choose
fig = slide(7, "STEP 4 · PLAY THE BEST", "Pick the action worth the most chips",
            "Raise wins here, mostly because the model says they fold 45% of the time. Against a player who never folds, the same maths would say: just call.")
ax = fig.add_axes([0.2, 0.22, 0.6, 0.5]); clean(ax)
ev = [0.0, 6.56, 8.12]
ax.bar(["fold", "call", "raise"], ev, color=["#cfcec9", "#cfcec9", RAISE], width=0.55)
for i, v in enumerate(ev):
    ax.text(i, v + 0.3, "0 chips" if v == 0 else f"{v:+.2f} chips", ha="center", fontsize=17, weight="bold" if i == 2 else "normal")
ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.tick_params(axis="x", labelsize=17)
ax.set_ylim(0, 10)
ax.text(2, 9.4, "✔ play this", ha="center", fontsize=16, color=INK, weight="bold")
save(fig, 7)

# 8 - learn after the hand
fig = slide(8, "AFTER THE HAND · LEARN", "Update the table with what they did",
            "Cards shown: count the action in its real bucket. Cards hidden (they folded): split the count over the buckets by how likely each one was.")
ax = blank(fig, [0.05, 0.16, 0.9, 0.62]); ax.set_xlim(0, 16); ax.set_ylim(0, 8)
ax.text(0.3, 7.2, "Cards shown at the end  →  HARD update", fontsize=19, weight="bold")
for i in range(5):
    ax.add_patch(FancyBboxPatch((0.5 + 1.45 * i, 4.9), 1.3, 1.3, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=BUCKET[i] if i == 3 else "#ecebe7", ec="none"))
    ax.text(1.15 + 1.45 * i, 5.55, "+1" if i == 3 else "0", ha="center", va="center", fontsize=17,
            color="white" if i == 3 else INK2, weight="bold")
    ax.text(1.15 + 1.45 * i, 4.5, BNAMES[i].replace("Very ", "V. "), ha="center", fontsize=11, color=INK2)
ax.text(8.2, 5.4, "they held a Strong hand and raised\n→ +1 to 'Strong: raise'", fontsize=15)
ax.text(0.3, 3.2, "Cards never shown  →  SOFT update", fontsize=19, weight="bold")
soft = [0.35, 0.41, 0.21, 0.03, 0.00]
for i, v in enumerate(soft):
    ax.add_patch(FancyBboxPatch((0.5 + 1.45 * i, 0.9), 1.3, 1.3, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=BUCKET[i], ec="none", alpha=0.25 + 0.75 * v / 0.41))
    ax.text(1.15 + 1.45 * i, 1.55, f"+{v:.2f}", ha="center", va="center", fontsize=15,
            color="white" if v > 0.2 else INK, weight="bold")
    ax.text(1.15 + 1.45 * i, 0.5, BNAMES[i].replace("Very ", "V. "), ha="center", fontsize=11, color=INK2)
ax.text(8.2, 1.3, "they folded to our bet\n→ the 1 is split: mostly weak hands", fontsize=15)
save(fig, 8)

# 9 - over many hands
fig = slide(9, "OVER MANY HANDS", "The table gets closer to the truth",
            "Against the Calling Station, after ~200 hands the agent plays almost like an agent that is told the opponent's real strategy.")
ax1 = fig.add_axes([0.08, 0.2, 0.38, 0.52]); clean(ax1)
hands = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
err = [0.189, 0.099, 0.070, 0.058, 0.050, 0.047, 0.042, 0.040, 0.039, 0.037, 0.035]
ax1.plot(hands, err, color=FOLD, lw=2.5, marker="o", ms=6)
ax1.set_title("how wrong the table is (model error)", fontsize=14, color=INK2, loc="left")
ax1.text(0, 0.197, "0.19", fontsize=13, weight="bold"); ax1.text(880, 0.045, "0.035", fontsize=13, weight="bold")
ax1.set_xlabel("hands watched", fontsize=13); ax1.set_ylim(0, 0.22); ax1.set_yticks([])
ax2 = fig.add_axes([0.56, 0.2, 0.38, 0.52]); clean(ax2)
chips = [0.67, 0.76, 0.85, 0.85, 0.86, 0.87, 0.86, 0.85, 0.85, 0.87, 0.87]
ax2.plot(hands, chips, color=RAISE, lw=2.5, marker="o", ms=6)
ax2.axhline(0.89, color=INK2, ls="--", lw=1.2); ax2.text(420, 0.905, "agent that knows the truth: 0.89", fontsize=12,
                                                         color=INK2)
ax2.axhline(0.67, color=MUTED, ls=":", lw=1.2); ax2.text(420, 0.635, "no learning: 0.67", fontsize=12, color=INK2)
ax2.set_title("chips won per hand", fontsize=14, color=INK2, loc="left")
ax2.set_xlabel("hands watched", fontsize=13); ax2.set_ylim(0.55, 0.97)
save(fig, 9)

# 10 - the loop
fig = slide(10, "THE WHOLE THING", "One loop, every hand",
            "Only the table changes from hand to hand. Everything else — reading, predicting, looking ahead — uses it.")
ax = blank(fig, [0.05, 0.14, 0.9, 0.66]); ax.set_xlim(0, 16); ax.set_ylim(0, 8)
steps = [("1  See", "own cards + board"), ("2  Read", "their likely hands"), ("3  Predict", "their reply"),
         ("4  Look ahead", "chips per action"), ("5  Play", "the best action"), ("6  Learn", "update the table")]
pos = [(0.6, 5.3), (5.8, 5.3), (11.0, 5.3), (11.0, 1.0), (5.8, 1.0), (0.6, 1.0)]
for (t, sub), (x, y) in zip(steps, pos):
    col = RAISE if t.endswith("Learn") else INK2
    ax.add_patch(FancyBboxPatch((x, y), 4.3, 1.7, boxstyle="round,pad=0.05,rounding_size=0.2", fc="white", ec=col,
                                lw=2.2))
    ax.text(x + 2.15, y + 1.1, t, ha="center", fontsize=19, weight="bold")
    ax.text(x + 2.15, y + 0.4, sub, ha="center", fontsize=14, color=INK2)
for a, b in (((4.9, 6.15), (5.8, 6.15)), ((10.1, 6.15), (11.0, 6.15)), ((13.15, 5.3), (13.15, 2.7)),
             ((11.0, 1.85), (10.1, 1.85)), ((5.8, 1.85), (4.9, 1.85)), ((2.75, 2.7), (2.75, 5.3))):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color=INK2, lw=2))
ax.add_patch(FancyBboxPatch((6.2, 3.35), 3.6, 1.2, boxstyle="round,pad=0.05,rounding_size=0.2", fc=BUCKET[0],
                            ec="none", alpha=0.5))
ax.text(8.0, 3.95, "the table", ha="center", va="center", fontsize=18, weight="bold")
save(fig, 10)

# combined PDF + video (6 s per slide, short cross-fades)
pngs = [os.path.join(OUT, f"slide{n:02d}.png") for n in range(1, 11)]
from PIL import Image  # noqa: E402
imgs = [Image.open(p).convert("RGB") for p in pngs]
imgs[0].save(os.path.join(HERE, "explainer.pdf"), save_all=True, append_images=imgs[1:])
inputs, filt, last, t = [], [], "0:v", 0.0
per, fade = 6.0, 0.6
for p in pngs:
    inputs += ["-loop", "1", "-t", str(per), "-i", p]
for k in range(1, len(pngs)):
    t += per - fade
    filt.append(f"[{last}][{k}:v]xfade=transition=fade:duration={fade}:offset={t:.2f}[v{k}]")
    last = f"v{k}"
cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filt), "-map", f"[{last}]",
       "-pix_fmt", "yuv420p", "-r", "30", os.path.join(HERE, "explainer.mp4")]
subprocess.run(cmd, check=True)
print("done:", OUT, os.path.join(HERE, "explainer.mp4"))
