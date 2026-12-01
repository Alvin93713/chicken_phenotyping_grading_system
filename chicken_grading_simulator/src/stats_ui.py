"""統計圖表 page: average of each feature by age per breed, and individual growth."""

from __future__ import annotations

import hashlib
from html import escape as html_escape

import altair as alt
import pandas as pd
import streamlit as st

import ui_style
from database import age_label, get_all_chickens, group_summary, list_breeds
from grading import FEATURE_COLUMNS
from i18n import t

FEATURE_UNITS = {"weight_g": "g", "comb_area_cm2": "cm²", "shank_width_cm": "cm", "shank_length_cm": "cm"}
MAX_CHICKENS = 8  # individual growth: one line per chicken, at most the eight categorical colours

# Categorical slots (fixed order, never cycled; validated palette), stepped per theme.
SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_GRAY = "#8a8a8a"  # a ninth breed and later: no generated hue
AXIS_WIDTH = 52  # px for y-axis labels


def _is_dark() -> bool:
    return ui_style.current().get("theme") == ui_style.THEME_DARK


def _colors(domain: list) -> list[str]:
    """Colour follows the entity's fixed position in `domain` (breed list order / chosen order)."""
    slots = SERIES_DARK if _is_dark() else SERIES_LIGHT
    return [slots[i] if i < len(slots) else OTHER_GRAY for i in range(len(domain))]


def line_chart(df: pd.DataFrame, y_title: str, domain: list, y_format: str = ",.1f", y_zero: bool = False,
               y_max: float | None = None, show_n: bool = True) -> alt.LayerChart:
    """Lines over 週齡 (columns age, value, series, n): 2px lines, 8px+ markers, crosshair + tooltip on the
    nearest age, legend only for two or more series."""
    rule_color = "#474747" if _is_dark() else "#c2c2c2"
    legend = alt.Legend(title=None, orient="top", direction="horizontal") if df["series"].nunique() > 1 else None
    color = alt.Color("series:N", scale=alt.Scale(domain=domain, range=_colors(domain)), legend=legend)
    # Room above / below the data, so no point (or its hover target) pokes out and shrinks one plot more than
    # its neighbour: every plot keeps the same size and side-by-side charts line up.
    y_scale = (alt.Scale(zero=y_zero, domain=[0, y_max], padding=18) if y_max is not None
               else alt.Scale(zero=y_zero, padding=18))
    x = alt.X("age:Q", title=t("週齡"), axis=alt.Axis(format="d", tickMinStep=1),
              scale=alt.Scale(zero=False, nice=False, padding=16))
    # No rotated y title (hard to read in Chinese): the heading above the chart names the measure and unit.
    # Same y-axis width on every chart, so plots stacked or side by side line up whatever the labels are.
    y = alt.Y("value:Q", title=None, scale=y_scale,
              axis=alt.Axis(format=y_format, minExtent=AXIS_WIDTH, maxExtent=AXIS_WIDTH, labelFlush=True))
    tooltip = [alt.Tooltip("series:N", title=""), alt.Tooltip("age_text:N", title=t("週齡")),
               alt.Tooltip("value:Q", title=y_title, format=y_format)]
    if show_n:
        tooltip.append(alt.Tooltip("n:Q", title=t("隻數")))
    hover = alt.selection_point(fields=["age"], nearest=True, on="pointerover", clear="pointerout", empty=False)
    base = alt.Chart(df).encode(x=x, y=y, color=color)
    lines = base.mark_line(strokeWidth=3)
    points = base.mark_point(filled=True, size=144, opacity=1)
    # Invisible, larger hit targets carry the hover + tooltip (bigger than the visible mark).
    targets = base.mark_point(size=800, opacity=0).encode(tooltip=tooltip).add_params(hover)
    rule = alt.Chart(df).mark_rule(color=rule_color, strokeWidth=1).encode(x="age:Q").transform_filter(hover)
    focus = base.mark_point(filled=True, size=340, stroke="white", strokeWidth=2).transform_filter(hover)
    return alt.layer(rule, lines, points, focus, targets).properties(height=300)


def _chart_frame(entries, value_key, n_key="count"):
    rows = [{"age": e["age_weeks"], "age_text": age_label(e["age_weeks"]), "series": e["breed"],
             "value": e[value_key], "n": e[n_key]}
            for e in entries if e["age_weeks"] is not None and e[value_key] is not None]
    return pd.DataFrame(rows, columns=["age", "age_text", "series", "value", "n"])


# Streamlit's chart toolbar "Show data" swaps the chart for a table whose way back ("Show chart") is easy to
# miss, so the button is hidden (fullscreen stays; the Excel export has the numbers).
STATS_CSS = """<style>
/* Section titles (各週齡平均 / 個體成長) above the chart titles (one per feature). */
.stats-section-title { font-size: 1.75rem; font-weight: 800; line-height: 1.3; margin: .6rem 0 .1rem; }
.stats-chart-title { font-size: 1.05rem; font-weight: 700; line-height: 1.4; margin-bottom: .1rem; }
[data-testid="stElementToolbarButton"]:has(button[aria-label="Show data"]) { display: none !important; }
</style>"""

# 動態 style only: lines and points grow in from left to right once when a chart appears (axes stay put);
# no loop. The 靜態 style shows the charts complete, without animation.
CHART_MOTION_CSS = """<style>
[data-testid="stVegaLiteChart"] .mark-line,
[data-testid="stVegaLiteChart"] .mark-symbol {
  clip-path: inset(-12px 100% -12px -12px);
  animation: chart-grow 0.9s cubic-bezier(.25, .6, .3, 1) .1s forwards;
}
@keyframes chart-grow { to { clip-path: inset(-12px -12px -12px -12px); } }
@media (prefers-reduced-motion: reduce) {
  [data-testid="stVegaLiteChart"] .mark-line, [data-testid="stVegaLiteChart"] .mark-symbol {
    animation: none; clip-path: none;
  }
}
</style>"""


def pass_rate_cards(entries, breeds) -> None:
    """Each chosen breed's pass rate (passed / graded, every age), as rolling-number cards like the result
    cards; plain numbers in the 靜態 style."""
    metrics = []
    for breed in breeds:
        graded = sum(e["graded"] for e in entries if e["breed"] == breed)
        passed = sum(e["passed"] for e in entries if e["breed"] == breed)
        value = f"{passed / graded * 100:.1f}" if graded else "-"
        metrics.append((f"{breed} {t('通過率')} (%)", value, "rate"))
    if ui_style.is_motion():
        # The values in the class make the HTML differ when they change, so the digits roll again.
        key = hashlib.md5(repr(metrics).encode("utf-8")).hexdigest()[:8]
        st.markdown(ui_style.metric_cards_html(metrics, extra_class=f"pass-rate-cards rate-{key}"),
                    unsafe_allow_html=True)
    else:
        for (label, value, _), col in zip(metrics, st.container(key="pass_rate_static").columns(len(metrics))):
            col.metric(label, f"{value} %" if value != "-" else value)


def _y_format(feature: str) -> str:
    return ",.0f" if feature == "weight_g" else ",.2f"


def _chart_grid(charts) -> None:
    """(title, chart-or-None) pairs, two per row, in the given (feature) order."""
    for start in range(0, len(charts), 2):
        for col, (title, chart) in zip(st.columns(2, gap="medium"), charts[start:start + 2]):
            with col:
                st.markdown(f'<div class="stats-chart-title">{html_escape(title)}</div>', unsafe_allow_html=True)
                if chart is None:
                    st.info(t("此特徵尚無量測值。"))
                else:
                    st.altair_chart(chart, width="stretch")


def stats_page(page_heading) -> None:
    st.markdown(STATS_CSS, unsafe_allow_html=True)
    if ui_style.is_motion():
        st.markdown(CHART_MOTION_CSS, unsafe_allow_html=True)
    heading_col, rate_col = st.columns([3, 2], vertical_alignment="center")  # pass rate: top right
    with heading_col:
        page_heading("統計圖表", "各品系、週齡的平均表型與通過率，以及個體成長。")
    breeds = list_breeds()
    summary = group_summary()
    if not summary:
        st.info(t("目前沒有雞隻資料。"))
        return

    chosen = st.container(key="stats_filters").multiselect(t("品系"), breeds, default=breeds, key="stats_breeds")
    entries = [e for e in summary if e["breed"] in chosen]
    if not entries:
        st.info(t("請至少選擇一個品系。"))
        return
    with rate_col:
        pass_rate_cards(entries, [b for b in breeds if b in chosen])
    domain = [b for b in breeds if b in chosen]
    aged = [e for e in entries if e["age_weeks"] is not None]
    if not aged:
        st.info(t("尚無設定週齡的資料：在側邊欄選好週齡後量測，就能畫出成長曲線。"))
        return

    # Every feature's average by age, in feature order.
    feature_titles = {feature: f"{t(label)} ({FEATURE_UNITS[feature]})" for feature, label in FEATURE_COLUMNS.items()}
    st.markdown(f'<div class="stats-section-title">{html_escape(t("各週齡平均"))}</div>', unsafe_allow_html=True)
    charts = []
    for feature, title in feature_titles.items():
        frame = _chart_frame(aged, feature)
        charts.append((t("平均{feature}", feature=title),
                       None if frame.empty else line_chart(frame, title, domain, y_format=_y_format(feature))))
    _chart_grid(charts)
    unset = sum(e["count"] for e in entries if e["age_weeks"] is None)
    if unset:
        st.caption(t("未指定週齡的 {count} 筆不在曲線中。", count=unset))

    individual_growth(chosen, feature_titles)


def individual_growth(chosen_breeds, feature_titles) -> None:
    st.markdown(f'<div class="stats-section-title">{html_escape(t("個體成長"))}</div>', unsafe_allow_html=True)
    rows = [r for r in get_all_chickens() if r["breed"] in chosen_breeds and r["age_weeks"] is not None]
    ages_per_chicken = {}
    for row in rows:
        ages_per_chicken.setdefault(row["chicken_id"], set()).add(row["age_weeks"])
    candidates = sorted(cid for cid, ages in ages_per_chicken.items() if len(ages) >= 2)
    if not candidates:
        st.caption(t("同一隻雞在兩個以上週齡量測後，可在這裡比較個體成長。"))
        return
    picked = st.multiselect(t("選擇 chicken ID（最多 {n} 隻）", n=MAX_CHICKENS), candidates,
                            default=candidates[:min(3, len(candidates))], max_selections=MAX_CHICKENS,
                            key="stats_chickens")
    if not picked:
        return
    charts = []
    for feature, title in feature_titles.items():
        data = [{"age": row["age_weeks"], "age_text": age_label(row["age_weeks"]), "series": row["chicken_id"],
                 "value": float(row[feature]), "n": 1}
                for row in rows if row["chicken_id"] in picked and row.get(feature) is not None]
        frame = pd.DataFrame(data, columns=["age", "age_text", "series", "value", "n"])
        charts.append((title, None if frame.empty else line_chart(frame, title, picked, y_format=_y_format(feature),
                                                                  show_n=False)))
    _chart_grid(charts)
