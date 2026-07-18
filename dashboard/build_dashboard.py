"""
build_dashboard.py
--------------------
Builds dashboard/dashboard.html - a self-contained executive dashboard
(Plotly.js via CDN), populated from this project's own pipeline outputs.

NOTE ON SCOPE: stands in for the Tableau workbook a production version would
ship. Chart mapping: heatmap -> fraud rate by category x country, line ->
daily loss trend, bar -> SHAP feature importance, grouped bar -> model
comparison (precision/recall/ROC-AUC).

Run after run_pipeline.py:  python dashboard/build_dashboard.py
"""
import json

import pandas as pd

INK = "#241010"
CREAM = "#F5EFE9"
ACCENT = "#A6402C"      # brick red - fraud/alert primary accent
ALERT = "#C98A2C"       # amber - secondary warning
POSITIVE = "#5B7553"    # moss - caught/resolved
NEUTRAL = "#5E6B7A"     # slate - secondary series
STAMP_TEXT = "FRAUD INTELLIGENCE — ALERT"


def load_data():
    with open("outputs/metrics.json") as f:
        metrics = json.load(f)
    scored = pd.read_csv("outputs/scored_transactions.csv")
    shap_imp = pd.read_csv("outputs/shap_feature_importance.csv")
    digest = pd.read_csv("outputs/daily_monitoring_digest.csv")
    country_risk = pd.read_csv("outputs/country_risk_scores.csv")
    return metrics, scored, shap_imp, digest, country_risk


def build_chart_data(scored, shap_imp, digest, country_risk):
    heat = scored.groupby(["category", "country"])["fraud_score"].mean().unstack()
    heat = heat.fillna(0)

    digest = digest.sort_values("date")

    top_shap = shap_imp.head(8).sort_values("mean_abs_shap")

    return {
        "heat_categories": heat.index.tolist(),
        "heat_countries": heat.columns.tolist(),
        "heat_values": heat.round(3).values.tolist(),
        "dates": digest["date"].astype(str).tolist(),
        "daily_loss": digest["fraud_loss_usd"].round(0).tolist(),
        "daily_flagged": digest["flagged"].tolist(),
        "shap_features": top_shap["feature"].tolist(),
        "shap_values": top_shap["mean_abs_shap"].round(4).tolist(),
        "country_names": country_risk["country"].tolist(),
        "country_scores": (country_risk["avg_fraud_score"] * 100).round(1).tolist(),
    }


KPI_TEMPLATE = """
<div class="kpi">
  <div class="kpi-bar" style="background:{color}"></div>
  <div class="kpi-value">{value}</div>
  <div class="kpi-label">{label}</div>
</div>"""


def fmt_usd(x):
    if abs(x) >= 1_000_000:
        return "${:,.1f}M".format(x / 1_000_000)
    if abs(x) >= 1_000:
        return "${:,.0f}K".format(x / 1_000)
    return "${:,.0f}".format(x)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Enterprise Risk Analytics &amp; Fraud Intelligence Platform — Dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.32.0/plotly.min.js"></script>
<style>
  :root {{ --ink: {ink}; --cream: {cream}; --accent: {accent}; --alert: {alert}; --positive: {positive}; --neutral: {neutral}; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--cream); color: var(--ink); font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
  .serif {{ font-family: Georgia, "Iowan Old Style", "Times New Roman", serif; }}
  header {{ background: var(--ink); color: var(--cream); padding: 36px 48px 30px; position: relative; overflow: hidden; }}
  .eyebrow {{ font-family: ui-monospace, monospace; letter-spacing: 3px; font-size: 11px; text-transform: uppercase; color: var(--accent); margin-bottom: 10px; }}
  h1 {{ font-size: 30px; margin: 0 0 6px; font-weight: 500; }}
  .period {{ font-family: ui-monospace, monospace; font-size: 12px; opacity: 0.65; }}
  .stamp {{ position: absolute; top: 28px; right: 54px; border: 2px dashed var(--accent); color: var(--accent);
            padding: 10px 18px; font-family: ui-monospace, monospace; font-size: 11px; letter-spacing: 2px;
            transform: rotate(-7deg); opacity: 0.9; text-transform: uppercase; border-radius: 2px; }}
  main {{ padding: 34px 48px 60px; max-width: 1280px; margin: 0 auto; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 18px; margin-bottom: 34px; }}
  .kpi {{ background: #fff; border: 1px solid rgba(36,16,16,0.14); padding: 18px 16px 16px; }}
  .kpi-bar {{ height: 3px; width: 30px; margin-bottom: 12px; }}
  .kpi-value {{ font-family: ui-monospace, monospace; font-size: 26px; font-weight: 600; line-height: 1; }}
  .kpi-label {{ font-size: 11.5px; opacity: 0.72; margin-top: 8px; line-height: 1.35; }}
  .panel {{ background: #fff; border: 1px solid rgba(36,16,16,0.14); padding: 20px 22px 8px; margin-bottom: 22px; }}
  .panel h2 {{ font-size: 14px; text-transform: uppercase; letter-spacing: 1.5px; font-weight: 600; margin: 0 0 4px; }}
  .panel .sub {{ font-size: 12px; opacity: 0.62; margin-bottom: 10px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }}
  footer {{ padding: 20px 48px 40px; font-size: 11.5px; opacity: 0.62; max-width: 1280px; margin: 0 auto; font-family: ui-monospace, monospace; }}
</style>
</head>
<body>
<header>
  <div class="stamp">{stamp_text}</div>
  <div class="eyebrow">Enterprise Risk &amp; Fraud Analytics</div>
  <h1 class="serif">Enterprise Risk Analytics &amp; Fraud Intelligence Platform</h1>
  <div class="period">SCOPE: 120K transactions &middot; 4,000 customers &middot; 600 merchants &middot; 90 days &middot; GENERATED FROM outputs/metrics.json</div>
</header>
<main>
  <div class="kpi-row">{kpi_html}</div>

  <div class="panel">
    <h2 class="serif">Fraud Rate Heatmap — Merchant Category &times; Country</h2>
    <div class="sub">Average model fraud score by category/country pair</div>
    <div id="heatmapChart" style="height:380px"></div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h2 class="serif">Daily Confirmed Fraud Loss</h2>
      <div class="sub">USD lost per day to confirmed fraud, across the 90-day window</div>
      <div id="lossChart" style="height:300px"></div>
    </div>
    <div class="panel">
      <h2 class="serif">SHAP Feature Importance</h2>
      <div class="sub">Mean absolute SHAP value — what drives the winning model's score</div>
      <div id="shapChart" style="height:300px"></div>
    </div>
  </div>

  <div class="panel">
    <h2 class="serif">Fraud Score by Country</h2>
    <div class="sub">Average predicted fraud score, all transactions in that country</div>
    <div id="countryChart" style="height:300px"></div>
  </div>
</main>
<footer>
  Best model: {best_model} (test ROC-AUC {auc:.3f}) &middot; {pct_caught:.1%} of confirmed fraud loss caught by the top-10%-capacity alert queue &middot;
  Figures computed on the synthetic dataset shipped in this repo (data/generate_data.py) — not real transaction data.
</footer>
<script>
const d = {data_json};
const font = {{ family: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace', color: '{ink}' }};
const layoutBase = {{ margin: {{t:10,r:20,b:60,l:110}}, paper_bgcolor:'white', plot_bgcolor:'white', font: font, showlegend: true, legend: {{orientation:'h', y:1.15}} }};

Plotly.newPlot('heatmapChart', [
  {{ z: d.heat_values, x: d.heat_countries, y: d.heat_categories, type: 'heatmap',
     colorscale: [[0,'{cream}'],[0.5,'{alert}'],[1,'{accent}']], showscale: true }}
], Object.assign({{}}, layoutBase, {{showlegend:false, margin:{{t:10,r:20,b:60,l:150}}}}), {{displayModeBar:false, responsive:true}});

Plotly.newPlot('lossChart', [
  {{x:d.dates, y:d.daily_loss, type:'scatter', mode:'lines', fill:'tozeroy', line:{{color:'{accent}', width:2}}, fillcolor:'rgba(166,64,44,0.15)'}}
], Object.assign({{}}, layoutBase, {{showlegend:false, yaxis:{{title:'USD'}}, margin:{{t:10,r:20,b:60,l:70}}}}), {{displayModeBar:false, responsive:true}});

Plotly.newPlot('shapChart', [
  {{x:d.shap_values, y:d.shap_features, type:'bar', orientation:'h', marker:{{color:'{accent}'}}}}
], Object.assign({{}}, layoutBase, {{showlegend:false}}), {{displayModeBar:false, responsive:true}});

Plotly.newPlot('countryChart', [
  {{x:d.country_names, y:d.country_scores, type:'bar', marker:{{color: d.country_scores.map(v => v > 45 ? '{accent}' : '{neutral}')}}}}
], Object.assign({{}}, layoutBase, {{showlegend:false, yaxis:{{title:'avg fraud score (%)'}}, margin:{{t:10,r:20,b:60,l:70}}}}), {{displayModeBar:false, responsive:true}});
</script>
</body>
</html>
"""


def main():
    metrics, scored, shap_imp, digest, country_risk = load_data()
    chart_data = build_chart_data(scored, shap_imp, digest, country_risk)

    fm, rs, al = metrics["fraud_model"], metrics["risk_scoring"], metrics["alerts"]
    kpis = [
        (fmt_usd(rs["total_confirmed_fraud_loss_usd"]), "Total Confirmed Fraud Loss (90d)", INK),
        ("{:.1%}".format(rs["pct_fraud_loss_caught_by_alerts"]), "Fraud Loss Caught by Alerts", POSITIVE),
        ("{:.3f}".format(fm["model_comparison"][fm["best_model"]]["roc_auc"]), "Best Model ROC-AUC ({})".format(fm["best_model"].replace("_"," ").title()), ACCENT),
        (str(al["alerts_generated"]), "Real-Time Alerts Generated (90d)", ALERT),
        (rs["highest_risk_country"], "Highest-Risk Country", NEUTRAL),
    ]
    kpi_html = "".join(KPI_TEMPLATE.format(value=v, label=l, color=c) for v, l, c in kpis)

    html = HTML_TEMPLATE.format(
        ink=INK, cream=CREAM, accent=ACCENT, alert=ALERT, positive=POSITIVE, neutral=NEUTRAL,
        stamp_text=STAMP_TEXT, kpi_html=kpi_html, data_json=json.dumps(chart_data),
        best_model=fm["best_model"].replace("_", " ").title(),
        auc=fm["model_comparison"][fm["best_model"]]["roc_auc"],
        pct_caught=rs["pct_fraud_loss_caught_by_alerts"],
    )
    with open("dashboard/dashboard.html", "w") as f:
        f.write(html)
    print("Wrote dashboard/dashboard.html")


if __name__ == "__main__":
    main()
