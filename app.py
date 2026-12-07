import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="ระบบพยากรณ์อุณหภูมิ", page_icon="🌡️", layout="wide")
LOOK = 48  # ชั่วโมงย้อนหลังที่โมเดลใช้
H = pd.Timedelta(hours=1)
C_PRED, C_REAL, C_GOOD, C_NAIVE, C_HIST = "#ff7a18", "#2563eb", "#16a34a", "#9333ea", "#94a3b8"

# ---------- สไตล์ ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Thai:wght@400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, label { font-family: 'Noto Sans Thai', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1100px; }
.hero { background: linear-gradient(120deg, #ff7a18 0%, #ff3d6e 100%); color: #fff;
        padding: 28px 34px; border-radius: 22px; margin-bottom: 22px;
        box-shadow: 0 12px 30px rgba(255, 61, 110, .25); }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 700; color: #fff; padding: 0; }
.hero p { margin: 8px 0 0; opacity: .92; font-size: .98rem; }
.card { background: #fff; border-radius: 16px; padding: 16px 20px; border: 1px solid #eee;
        border-left: 6px solid var(--c); box-shadow: 0 4px 14px rgba(0,0,0,.06); height: 100%; }
.card .lb { font-size: .85rem; color: #6b7280; }
.card .v { font-size: 1.9rem; font-weight: 700; color: #1f2937; line-height: 1.3; }
.note { padding: 12px 18px; border-radius: 12px; margin: 6px 0 18px; font-size: .95rem; }
.ok { background: #e9f8ef; color: #14532d; }
.warn { background: #fff4e0; color: #7a4a00; }
.good { background: #eef4ff; color: #1e3a8a; }
button[data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
h2, h3 { font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


def card(label, value, color=C_PRED, sub="&nbsp;"):
    return (f'<div class="card" style="--c:{color}"><div class="lb">{label}</div>'
            f'<div class="v">{value}</div><div class="lb">{sub}</div></div>')


def cards(items):
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(card(*it), unsafe_allow_html=True)


def note(text, kind="ok"):
    st.markdown(f'<div class="note {kind}">{text}</div>', unsafe_allow_html=True)


def chart(df, colors, xtype="T", height=330):
    """กราฟเส้นแบบ interactive (Altair มากับ Streamlit อยู่แล้ว)"""
    d = df.rename_axis("time").reset_index().melt("time", var_name="series", value_name="temp").dropna()
    names = [n for n in colors if n in df.columns]
    if xtype == "T":
        x = alt.X("time:T", title=None)
        tip_x = alt.Tooltip("time:T", title="เวลา", format="%d %b %H:%M")
    else:
        x = alt.X("time:Q", title="ชั่วโมงถัดไป")
        tip_x = alt.Tooltip("time:Q", title="ชั่วโมงถัดไป")
    base = alt.Chart(d).encode(
        x=x,
        y=alt.Y("temp:Q", title="อุณหภูมิ (°C)", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", legend=alt.Legend(title=None, orient="top"),
                        scale=alt.Scale(domain=names, range=[colors[n] for n in names])),
        tooltip=[tip_x, alt.Tooltip("series:N", title="ชุดข้อมูล"), alt.Tooltip("temp:Q", title="°C", format=".2f")],
    )
    layer = base.mark_line(strokeWidth=3, interpolate="monotone") + base.mark_point(size=35, filled=True)
    st.altair_chart(layer.properties(height=height).interactive(), use_container_width=True)


# ---------- โหลดโมเดลและข้อมูล ----------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model.keras")


@st.cache_data
def load_series():
    return pd.read_csv("hourly.csv", parse_dates=["datetime"]).set_index("datetime")["temp"]


meta = json.load(open("meta.json"))  # min, max, test_start, mae, rmse, naive_mae, naive_rmse
model, series = load_model(), load_series()
test_start = pd.Timestamp(meta["test_start"])


def predict_next(window):
    span = meta["max"] - meta["min"]
    x = ((np.asarray(window, dtype="float32") - meta["min"]) / span).reshape(1, LOOK, 1)
    return float(model.predict(x, verbose=0)[0, 0] * span + meta["min"])


def forecast_24(window):
    buf, out = list(window), []
    for _ in range(24):
        p = predict_next(buf[-LOOK:])
        out.append(p)
        buf.append(p)
    return out


# ---------- ส่วนหัว ----------
st.markdown(
    """
<div class="hero">
  <h1>🌡️ ระบบพยากรณ์อุณหภูมิรายชั่วโมง</h1>
  <p>โมเดล LSTM 2 ชั้น &nbsp;|&nbsp; ใช้ข้อมูลย้อนหลัง 48 ชั่วโมง &nbsp;|&nbsp; ชุดข้อมูล Open-Meteo Historical Weather</p>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["⏱️ พยากรณ์ชั่วโมงถัดไป", "🌤️ พยากรณ์ล่วงหน้า 24 ชั่วโมง", "📤 อัปโหลดข้อมูลของคุณ", "📋 ผลการทดลองและข้อควรระวัง"]
)

# ---------- Tab 1 ----------
with tab1:
    st.header("⏱️ พยากรณ์ชั่วโมงถัดไป")
    st.write("เลือกวันและเวลาที่ต้องการพยากรณ์ ระบบจะนำอุณหภูมิ 48 ชั่วโมงก่อนหน้ามาให้โมเดลทำนาย")
    with st.container(border=True):
        c1, c2 = st.columns(2)
        d = c1.date_input("วันที่", value=test_start.date(),
                          min_value=series.index[0].date(), max_value=series.index[-1].date())
        h = c2.slider("ชั่วโมงที่ต้องการพยากรณ์ (0-23)", 0, 23, 20)
    ts = pd.Timestamp(d) + pd.Timedelta(hours=h)
    window = series.loc[ts - LOOK * H: ts - H]

    if ts not in series.index or len(window) < LOOK:
        st.error("ข้อมูลไม่พอสำหรับช่วงเวลานี้ (ต้องมีข้อมูลย้อนหลังครบ 48 ชั่วโมง)")
    else:
        if ts >= test_start:
            note("🟢 ช่วงเวลานี้อยู่ในชุดทดสอบ (Test Set) โมเดลไม่เคยเห็นข้อมูลนี้ตอนฝึก ผลเชื่อถือได้", "ok")
        else:
            note("🟠 ช่วงเวลานี้อยู่ในชุดฝึก (Train/Validation) โมเดลเคยเห็นข้อมูลนี้แล้ว ผลอาจดูดีเกินจริง", "warn")
        pred, actual, naive = predict_next(window.values), series[ts], series[ts - H]
        e_l, e_n = abs(pred - actual), abs(naive - actual)
        cards([
            ("LSTM พยากรณ์", f"{pred:.2f} °C", C_PRED),
            ("ค่าจริง", f"{actual:.2f} °C", C_REAL),
            ("ความคลาดเคลื่อนของ LSTM", f"{e_l:.2f} °C", C_GOOD, "แม่นกว่า Naive ✓" if e_l < e_n else "&nbsp;"),
            ("ความคลาดเคลื่อนของ Naive", f"{e_n:.2f} °C", C_NAIVE, "ใช้ค่าชั่วโมงก่อนหน้าเป็นคำตอบ"),
        ])
        st.write("")
        chart_df = pd.DataFrame({"ค่าจริง": pd.concat([window, series[[ts]]])})
        chart_df["LSTM พยากรณ์"] = np.nan
        chart_df.iloc[-2:, 1] = [window.iloc[-1], pred]
        chart(chart_df, {"ค่าจริง": C_REAL, "LSTM พยากรณ์": C_PRED})

# ---------- Tab 2 ----------
with tab2:
    st.header("🌤️ พยากรณ์ล่วงหน้า 24 ชั่วโมง")
    st.write("โมเดลพยากรณ์ทีละชั่วโมง แล้วนำผลที่ได้ไปเป็นข้อมูลนำเข้าของชั่วโมงถัดไป (ความคลาดเคลื่อนจะสะสมมากขึ้นเรื่อยๆ)")
    with st.container(border=True):
        d2 = st.date_input("พยากรณ์ต่อจากวันที่ (เริ่ม 00:00)", value=test_start.date(),
                           min_value=series.index[0].date(), max_value=series.index[-1].date(), key="d2")
    start = pd.Timestamp(d2)
    w = series.loc[start - LOOK * H: start - H]
    if len(w) < LOOK:
        st.error("ข้อมูลย้อนหลังไม่ครบ 48 ชั่วโมง")
    else:
        idx = pd.date_range(start, periods=24, freq="h")
        fc = forecast_24(w.values)
        out = pd.DataFrame({"LSTM พยากรณ์": fc}, index=idx)
        out["ค่าจริง"] = series.reindex(idx)
        has_actual = out["ค่าจริง"].notna().all()
        items = [("สูงสุดที่พยากรณ์", f"{max(fc):.2f} °C", C_PRED),
                 ("ต่ำสุดที่พยากรณ์", f"{min(fc):.2f} °C", C_REAL),
                 ("ค่าเฉลี่ย", f"{np.mean(fc):.2f} °C", C_NAIVE)]
        if has_actual:
            items.append(("MAE ของ 24 ชั่วโมงนี้", f"{(out['LSTM พยากรณ์'] - out['ค่าจริง']).abs().mean():.2f} °C", C_GOOD))
        cards(items)
        st.write("")
        hist = w.iloc[-24:].rename("ข้อมูลย้อนหลัง")
        chart(pd.concat([hist.to_frame(), out], axis=1),
              {"ข้อมูลย้อนหลัง": C_HIST, "ค่าจริง": C_REAL, "LSTM พยากรณ์": C_PRED})

# ---------- Tab 3 ----------
with tab3:
    st.header("📤 อัปโหลดข้อมูลของคุณ")
    st.write("ไฟล์ CSV ต้องมีคอลัมน์อุณหภูมิเป็นรายชั่วโมง (หน่วย °C) อย่างน้อย 48 แถว เรียงจากอดีตไปปัจจุบัน")
    up = st.file_uploader("เลือกไฟล์ CSV", type="csv")
    if up:
        df = pd.read_csv(up)
        st.dataframe(df.tail(), use_container_width=True)
        num_cols = df.select_dtypes("number").columns
        if len(num_cols) == 0:
            st.error("ไม่พบคอลัมน์ตัวเลขในไฟล์")
        else:
            col = st.selectbox("เลือกคอลัมน์ที่เป็นอุณหภูมิ", num_cols)
            vals = df[col].dropna().values
            if len(vals) < LOOK:
                st.error(f"ข้อมูลมีเพียง {len(vals)} แถว ต้องมีอย่างน้อย {LOOK} แถว")
            else:
                f = forecast_24(vals[-LOOK:])
                cards([("พยากรณ์ชั่วโมงถัดไป", f"{f[0]:.2f} °C", C_PRED),
                       ("พยากรณ์อีก 24 ชั่วโมง", f"{f[-1]:.2f} °C", C_REAL)])
                st.write("")
                chart(pd.DataFrame({"พยากรณ์ 24 ชม. ข้างหน้า": f}, index=range(1, 25)),
                      {"พยากรณ์ 24 ชม. ข้างหน้า": C_PRED}, xtype="Q")

# ---------- Tab 4 ----------
with tab4:
    st.header("📋 ผลการทดลองและข้อควรระวัง")
    gain = (meta["naive_mae"] - meta["mae"]) / meta["naive_mae"] * 100
    cards([
        ("MAE ของ Naive (baseline)", f"{meta['naive_mae']:.3f} °C", C_NAIVE),
        ("MAE ของ LSTM", f"{meta['mae']:.3f} °C", C_PRED),
        ("LSTM ดีกว่า Naive", f"{gain:+.1f}%", C_GOOD, "เทียบจาก MAE บนชุดทดสอบ"),
    ])
    st.write("")
    res = pd.DataFrame({
        "โมเดล": ["Naive (baseline)", "LSTM 2 ชั้น"],
        "MAE (°C)": [meta["naive_mae"], meta["mae"]],
        "RMSE (°C)": [meta["naive_rmse"], meta["rmse"]],
    }).set_index("โมเดล")
    st.table(res.style.format("{:.3f}"))
    if os.path.exists("results.png"):
        st.image("results.png", caption="กราฟ Loss และผลบนชุดทดสอบ", use_container_width=True)
    note(
        "<b>ข้อควรระวัง</b><br>"
        "• ข้อมูลเป็นอุณหภูมิของสถานที่เดียว อาจใช้กับพื้นที่อื่นไม่ได้<br>"
        "• ช่วงที่อากาศเปลี่ยนกะทันหัน (เช่น ฝนตกหนัก พายุ) โมเดลพยากรณ์ได้ยาก เพราะใช้แค่อุณหภูมิย้อนหลังอย่างเดียว<br>"
        "• การพยากรณ์ล่วงหน้าหลายชั่วโมงจะคลาดเคลื่อนสะสม<br>"
        "• โมเดลนี้ไม่ใช่การพยากรณ์อากาศจริง ไม่ควรใช้ตัดสินใจที่มีผลกระทบสูง",
        "good",
    )

st.caption("พัฒนาโดยใช้ TensorFlow/Keras และ Streamlit")