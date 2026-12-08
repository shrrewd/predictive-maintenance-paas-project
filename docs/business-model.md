# Business Model Canvas, Subscription Tiers & Financial Analysis

> **Academic Honesty Note:** Technical capabilities (API-key enforcement, machine quotas, rate limits, batch gating, subset gating, and model accuracy on NASA C-MAPSS) are **verified in this repository**. Commercial pricing, factory downtime costs, cloud hosting estimates, and break-even scenarios below are **modeled financial assumptions** built for business-case evaluation.

---

## 1. Business Model Canvas (9 Blocks)

| Block | Design for Smart Factory Predictive Maintenance PaaS |
|---|---|
| **1. Customer Segments** | • Small-to-midsize manufacturers (SMEs, 5–200 rotating machines: pumps, compressors, blowers, turbines)<br>• Tier-2/3 automotive, aerospace, and packaging suppliers lacking in-house data science & streaming infrastructure teams |
| **2. Value Propositions** | • **Prevent unplanned downtime:** Early RUL warnings (`< 50` / `< 24` cycles) replace reactive repairs<br>• **Stop wasteful calendar servicing:** NASA C-MAPSS engines fail across a `128–362` cycle spread — condition-based alerts fit true wear instead of one fixed interval<br>• **Zero ML/infra CapEx:** Ready-to-use MQTT ingestion, PyTorch RUL API, and Grafana dashboards via a single API key |
| **3. Channels** | • Direct B2B sales to plant/maintenance managers<br>• Industrial IoT gateway integrators & PLC/SCADA partners<br>• Self-serve developer portal (`/portal`, `/docs`) for pilot onboarding |
| **4. Customer Relationships** | • **Basic:** Self-serve onboarding, automated Grafana alerts & portal<br>• **Pro:** Guided sensor mapping + priority email/webhook setup<br>• **Enterprise:** Dedicated MLOps engineer, custom retraining, SLA |
| **5. Revenue Streams** | • Monthly Recurring Revenue (MRR) across 3 PaaS subscription tiers (**Basic / Pro / Enterprise**)<br>• Optional one-time edge gateway onboarding / custom model calibration fee |
| **6. Key Resources** | • Trained PyTorch LSTM + condition-aware normalizers (`FD001`–`FD004`)<br>• Multi-tenant FastAPI gateway (`auth.py`) + Mosquitto/KRaft Kafka/TimescaleDB stack<br>• Verified benchmark evidence (`9.57–10.88` cycles MAE across C-MAPSS subsets) |
| **7. Key Activities** | • Operating 24/7 telemetry ingestion, inference, and alerting<br>• Model retraining & operating-regime calibration for new machine types<br>• Monitoring drift, latency, and tenant SLA compliance |
| **8. Key Partnerships** | • IIoT sensor & MQTT gateway hardware OEMs<br>• Cloud hosting providers (Oracle Cloud Infrastructure / AWS)<br>• Regional industrial maintenance & reliability contractors |
| **9. Cost Structure** | • **Variable:** Per-tenant cloud compute, TimescaleDB storage, bandwidth<br>• **Fixed:** Shared platform infrastructure, GPU retraining compute, MLOps/support engineering, customer acquisition (CAC) |

---

## 2. Subscription Tiers & Live Code Enforcement

All rate limits, machine quotas, model subsets, and batch permissions below are actively enforced in [`services/inference_service/api/auth.py`](../services/inference_service/api/auth.py):

| Feature / Limit | **Basic** | **Pro** | **Enterprise** |
|---|---:|---:|---:|
| **Monthly Price *(modeled)*** | **\$199 / mo** | **\$699 / mo** | **\$2,499 / mo** |
| **Annual Billing *(modeled)*** | \$2,388 / yr | \$8,388 / yr | \$29,988 / yr |
| **Max Monitored Machines** *(verified)* | **5 machines** | **50 machines** | **Unlimited** |
| **API Rate Limit** *(verified)* | **30 req/min** | **120 req/min** | **1,000 req/min** |
| **Allowed Models** *(verified)* | `FD001` (single regime) | `FD001`–`FD004` (multi-regime) | `FD001`–`FD004` + custom |
| **Batch Prediction (`/predict/batch`)** *(verified)* | Blocked (`HTTP 403`) | **Enabled** | **Enabled** |
| **Confidence Intervals & Grafana Alerts** | Standard RUL + Alerts | + 95% MC-Dropout CI + Webhooks | + Dedicated SLA & Private VPC |

*Why tier by machine count + multi-regime capability?*  
A small single-line workshop only runs constant-speed equipment (`FD001`-like) and needs ≤ 5 machines monitored cheaply. Larger plants operate variable-load/speed machinery across multiple regimes (`FD002`/`FD004`), need batch fleet scoring, and get high economic value from protecting up to 50+ machines.

---

## 3. Customer ROI Model *(Modeled Scenario)*

Why would a plant manager pay \$199–\$699/month?

### Case A: 20-Machine Plant on **Pro Plan** (\$699/mo)
- **Year-1 Customer Cost:** `12 × \$699` subscription (`\$8,388`) + `\$1,500` one-time edge MQTT gateway/setup = **\$9,888**
- **Modeled Annual Benefit:**
  - Avoiding **1 unplanned critical breakdown/year** (assumed 4 hours line downtime + emergency callout & expedited parts) = **\$15,000/yr**
  - Reducing unnecessary fixed-calendar part replacements across 20 machines = **\$3,000/yr**
  - **Total Modeled Gross Benefit:** **\$18,000/yr**
- **Year-1 Net Savings:** `\$18,000 - \$9,888` = **+\$8,112** (**82.0% Year-1 ROI**)
- **Payback Period:** `\$9,888 / (\$18,000 / 12)` = **6.6 months**
- **Year-2+ Ongoing ROI:** `(\$18,000 - \$8,388) / \$8,388` = **114.6%**

### Case B: 5-Machine Workshop on **Basic Plan** (\$199/mo)
- **Year-1 Customer Cost:** `12 × \$199` (`\$2,388`) + `\$500` gateway setup = **\$2,888**
- **Modeled Annual Benefit:** Avoiding **1 unplanned breakdown/year** (`\$6,000`)
- **Year-1 Net Savings:** `\$6,000 - \$2,888` = **+\$3,112** (**107.8% Year-1 ROI**, **5.8-month** payback)

---

## 4. Provider Unit Economics & Break-Even Analysis *(Modeled)*

### Per-Tenant Gross Margin (Commercial Hosting Scale)
*(Pilot deployments fit inside Oracle Cloud's Always-Free 12 GB VM at ~\$0 marginal infra cost; the table below models scaled multi-tenant commercial cloud hosting.)*

| Tier | Price (MRR) | Assumed Variable COGS / Tenant* | Gross Contribution | Gross Margin |
|---|---:|---:|---:|---:|
| **Basic** | \$199 | \$25 | \$174 | 87.4% |
| **Pro** | \$699 | \$75 | \$624 | 89.3% |
| **Enterprise** | \$2,499 | \$250 | \$2,249 | 90.0% |

*\*Variable COGS covers incremental Kafka/TimescaleDB storage, inference container compute, and support bandwidth.*

### Monthly Fixed Operating Costs (Assumed SaaS Baseline)
- Shared core cloud infrastructure, Prometheus/Grafana monitoring & GPU retraining: **\$800 / mo**
- Engineering / MLOps maintenance & customer support allocation: **\$4,500 / mo**
- Sales, marketing & onboarding overhead: **\$1,700 / mo**
- **Total Monthly Fixed Cost:** **\$7,000 / mo**

### Break-Even Calculation
1. **Blended Customer Mix (50% Basic / 40% Pro / 10% Enterprise):**
   - Weighted Average Revenue Per User (ARPU): `0.50(\$199) + 0.40(\$699) + 0.10(\$2,499)` = **\$629.00 / mo**
   - Weighted Variable COGS: `0.50(\$25) + 0.40(\$75) + 0.10(\$250)` = **\$67.50 / mo**
   - Blended Contribution Margin: `\$629.00 - \$67.50` = **\$561.50 / tenant / mo** (**89.3%** gross margin)
   - **Break-Even Customer Count:** `\$7,000 / \$561.50 = 12.47` → **13 paying customers**
     *(e.g., 7 Basic + 5 Pro + 1 Enterprise = \$7,387 MRR / \$6,587 contribution; adding 1 more Pro reaches 7 Basic + 6 Pro + 1 Enterprise = **\$8,086 MRR**, **+\$211/mo** net profit).*
2. **Pro-Only Break-Even:** `\$7,000 / \$624 = 11.22` → **12 Pro customers** (`\$8,388` MRR, `+\$488/mo` net profit).

---

## 5. Key Risks & Mitigations

| Risk | Impact | Mitigation in System & Strategy |
|---|---|---|
| **Domain shift** (real factory sensors differ from NASA C-MAPSS) | Higher RUL error on new equipment | Condition-aware clustering (`ConditionNormalizer`), MC-Dropout confidence intervals, and pilot calibration period before billing |
| **Late prediction liability** | Customer blames missed breakdown | Asymmetric NASA scoring prioritizes early warnings; conservative RUL alert thresholds (`< 50` warning, `< 24` critical) + SLA disclaimers |
| **Alert fatigue** | Plant operators mute alarms | Per-rule cooldowns (`alert_rules.py`) + Grafana `for`/grouping policies |
| **Low-margin SMB churn** | Slow payback on onboarding | Self-serve MQTT/API onboarding (`docker-compose.yml` + `/portal`) keeps setup cost low |
