# Hotel Booking Cancellation Risk Assistant for Reservation Staff
from datetime import date, timedelta
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Hotel Cancellation Risk Assistant",
    page_icon="🏨",
    layout="centered",
)
st.title("🏨 Hotel Cancellation Risk Assistant")
st.write("Estimate booking cancellation risk at reservation time and review key drivers before arrival.")

# 1. Load fitted pipeline and training-only metadata (relative path works on Linux & Windows)
MODEL_PATH = Path(__file__).parent / "models" / "hotel_cancel_model.joblib"
try:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    meta = bundle["metadata"]
except Exception:
    st.error("Could not load the trained model bundle. Ensure models/hotel_cancel_model.joblib exists.")
    st.stop()

STAFF_LABELS = {
    "lead_time": "Booking lead time (days)",
    "market_segment": "Market segment",
    "total_of_special_requests": "Special requests",
    "previous_cancellations": "Prior cancellations",
    "adr": "Average daily rate (EUR)",
    "hotel": "Hotel type",
    "customer_type": "Customer type",
    "distribution_channel": "Distribution channel",
    "arrival_date_month": "Arrival month",
    "arrival_date_week_number": "Arrival week number",
    "arrival_date_day_of_month": "Arrival day of month",
    "stays_in_weekend_nights": "Weekend nights",
    "stays_in_week_nights": "Weeknights",
    "adults": "Adults",
    "children": "Children",
    "babies": "Babies",
    "meal": "Meal plan",
    "is_repeated_guest": "Repeated guest",
    "previous_bookings_not_canceled": "Prior completed bookings",
    "reserved_room_type": "Reserved room type",
}

MEAL_LABELS = {
    "BB": "BB — Bed & Breakfast",
    "HB": "HB — Half Board",
    "FB": "FB — Full Board",
    "SC": "SC — No meal plan (Self-Catering)",
    "Undefined": "Undefined — No meal plan",
}

CHANNEL_LABELS = {
    "TA/TO": "TA/TO — Travel Agent / Tour Operator",
    "Direct": "Direct — Direct booking",
    "Corporate": "Corporate — Corporate account",
    "GDS": "GDS — Global Distribution System",
}

CUSTOMER_LABELS = {
    "Transient": "Transient — Individual guest",
    "Transient-Party": "Transient-Party — Small group",
    "Contract": "Contract — Contracted allotment",
    "Group": "Group — Group booking",
}


def derive_arrival_fields(arrival_dt: date) -> tuple[str, int, int]:
    """Derive month name, dataset-matching Sunday-start week number, and day of month."""
    month_name = arrival_dt.strftime("%B")
    day_num = arrival_dt.day
    jan1 = date(arrival_dt.year, 1, 1)
    week_num = int(arrival_dt.strftime("%U")) + (0 if jan1.weekday() == 6 else 1)
    return month_name, week_num, day_num


# 2. Staff booking input form
cats = meta["categories"]
seg_options = [x for x in cats["market_segment"] if x != "Undefined"]
chan_options = [x for x in cats["distribution_channel"] if x != "Undefined"]
cust_options = cats["customer_type"]

with st.form("booking_form"):
    st.subheader("Booking Details")
    col1, col2 = st.columns(2)
    today = date.today()
    with col1:
        hotel = st.selectbox("Hotel", cats["hotel"])
        booking_dt = st.date_input(
            "Booking date",
            value=today,
            min_value=date(2015, 1, 1),
            max_value=date(today.year + 2, 12, 31),
            help="Date the reservation is created; used with Arrival date to compute lead time.",
        )
        arrival_dt = st.date_input(
            "Arrival date",
            value=today + timedelta(days=30),
            min_value=date(2015, 1, 1),
            max_value=date(today.year + 2, 12, 31),
            help="Guest check-in date; lead time is calculated as Arrival date minus Booking date.",
        )
        adr = st.number_input(
            "Average daily rate (EUR)",
            min_value=0.0,
            value=100.0,
            step=5.0,
            help="Average nightly room rate in EUR at booking time.",
        )
        weekend_nights = st.number_input("Weekend nights", min_value=0, value=1, step=1)
        week_nights = st.number_input("Weeknights", min_value=0, value=2, step=1)
    with col2:
        market_segment = st.selectbox(
            "Market segment",
            seg_options,
            index=seg_options.index("Online TA") if "Online TA" in seg_options else 0,
        )
        distribution_channel = st.selectbox(
            "Distribution channel",
            chan_options,
            index=chan_options.index("TA/TO") if "TA/TO" in chan_options else 0,
            format_func=lambda x: CHANNEL_LABELS.get(x, x),
        )
        customer_type = st.selectbox(
            "Customer type",
            cust_options,
            index=cust_options.index("Transient") if "Transient" in cust_options else 0,
            format_func=lambda x: CUSTOMER_LABELS.get(x, x),
            help="Booking category: individual (Transient), small group, contract, or group block.",
        )
        reserved_room_type = st.selectbox(
            "Reserved room type",
            cats["reserved_room_type"],
            help="Internal hotel room-type code requested at initial booking (A–P).",
        )
        meal = st.selectbox(
            "Meal plan",
            cats["meal"],
            format_func=lambda x: MEAL_LABELS.get(x, x),
        )
        special_requests = st.number_input("Special requests", min_value=0, value=0, step=1)

    st.subheader("Guests & History")
    g1, g2, g3 = st.columns(3)
    with g1:
        adults = st.number_input("Adults", min_value=0, value=2, step=1)
        repeated = st.checkbox("Repeated guest", value=False)
    with g2:
        children = st.number_input("Children", min_value=0, value=0, step=1)
        prev_cancels = st.number_input("Prior cancellations", min_value=0, value=0, step=1)
    with g3:
        babies = st.number_input("Babies", min_value=0, value=0, step=1)
        prev_kept = st.number_input("Prior completed bookings", min_value=0, value=0, step=1)

    submitted = st.form_submit_button(
        "Assess Cancellation Risk",
        type="primary",
        use_container_width=True,
    )

# 3. Validate inputs, predict risk, and explain compared with a typical booking
if submitted:
    if booking_dt > arrival_dt:
        st.error("Booking date cannot be after the arrival date.")
        st.stop()
    if adults + children + babies < 1:
        st.error("A booking must include at least one guest (adults, children, or babies).")
        st.stop()
    if weekend_nights + week_nights < 1:
        st.error("A booking must include at least one night (weekend or weeknight).")
        st.stop()

    lead_time = (arrival_dt - booking_dt).days
    arr_month, arr_week, arr_day = derive_arrival_fields(arrival_dt)
    row_dict = {
        "hotel": hotel,
        "lead_time": int(lead_time),
        "arrival_date_month": arr_month,
        "arrival_date_week_number": int(arr_week),
        "arrival_date_day_of_month": int(arr_day),
        "stays_in_weekend_nights": int(weekend_nights),
        "stays_in_week_nights": int(week_nights),
        "adults": int(adults),
        "children": float(children),
        "babies": int(babies),
        "meal": meal,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "is_repeated_guest": int(repeated),
        "previous_cancellations": int(prev_cancels),
        "previous_bookings_not_canceled": int(prev_kept),
        "reserved_room_type": reserved_room_type,
        "customer_type": customer_type,
        "adr": float(adr),
        "total_of_special_requests": int(special_requests),
    }

    for feat in meta["num_features"]:
        low, high = meta["bounds"][feat]
        val = row_dict[feat]
        if not np.isfinite(val) or val < low or val > high:
            st.warning(
                f"{STAFF_LABELS[feat]} ({val:g}) is outside the training range ({low:g} to {high:g}). "
                "Prediction may be less reliable."
            )

    if arrival_dt.year < 2015 or arrival_dt.year > 2017:
        st.warning("The model was trained on 2015-2017 bookings; treat this estimate as experimental.")

    X = pd.DataFrame([row_dict], columns=meta["features"])
    prob = float(model.predict_proba(X)[0, 1])
    low_max = meta["risk_limits"]["low_max"]
    high_min = meta["risk_limits"]["high_min"]

    if prob < low_max:
        st.success(f"Cancellation Risk: **Low** ({prob:.1%})")
        action_text = "Standard booking confirmation; suitable for normal room inventory planning."
    elif prob < high_min:
        st.warning(f"Cancellation Risk: **Medium** ({prob:.1%})")
        action_text = "Send an automated confirmation reminder 7 days before arrival."
    else:
        st.error(f"Cancellation Risk: **High** ({prob:.1%})")
        action_text = "Request a deposit or prepayment, or confirm guest intent directly before holding inventory."

    st.info(f"**Suggested action (suggestion only — not tested to reduce cancellations):** {action_text}")

    # 4. Local explanation compared with a typical training booking
    changes = {}
    for feat in meta["features"]:
        changed = X.copy()
        changed[feat] = meta["reference"][feat]
        changes[feat] = prob - float(model.predict_proba(changed)[0, 1])

    top_drivers = (
        pd.Series(changes)
        .loc[lambda s: s.abs() >= 0.01]
        .reindex(pd.Series(changes).loc[lambda s: s.abs() >= 0.01].abs().sort_values(ascending=False).index)
        .head(4)
    )

    st.subheader("Why this booking got this score")
    if top_drivers.empty:
        st.write("No single booking detail stood out strongly on its own.")
    else:
        with st.container(border=True):
            for feat, diff in top_drivers.items():
                raw_val = row_dict[feat]
                if isinstance(raw_val, (int, float)) and float(raw_val).is_integer():
                    val_str = str(int(raw_val))
                else:
                    val_str = str(raw_val)
                left, right = st.columns([4, 1], vertical_alignment="center")
                left.markdown(f"**{STAFF_LABELS[feat]}**: {val_str}")
                with right:
                    if diff > 0:
                        st.badge("Increased risk", color="orange")
                    else:
                        st.badge("Reduced risk", color="green")
    st.caption(
        "Each factor is compared with a typical booking, one at a time. "
        "These are hints about the model's estimate, not proven causes."
    )
