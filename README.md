# Hotel Booking Cancellation Risk Assistant

A machine learning classification project and production-ready Streamlit application that helps hotel reservation staff assess booking cancellation risk (`is_canceled`) at booking time.

## Project Structure
- `Hotel_Cancellation_ML_Project.ipynb`: Full end-to-end notebook (data understanding, leakage audit, group-aware stratified split, training-only EDA, preprocessing pipeline, cross-validation, tuning, holdout evaluation, XAI, and model serialization).
- `app.py`: Staff-facing Streamlit application showing cancellation risk tier (`Low` / `Medium` / `High`), risk probability, plain-English factors compared with a typical booking, and suggested actions.
- `models/hotel_cancel_model.joblib`: Compressed fitted `HistGradientBoostingClassifier` pipeline and training-only metadata (`0.28 MB`).
- `requirements.txt`: Pinned Python dependencies.

## Local Setup & Run
Use **Python 3.12** (also the default supported version on Streamlit Community Cloud):
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Key Modeling & Leakage Safeguards
- Dropped post-booking leakage and unavailable fields (`reservation_status`, `reservation_status_date`, `arrival_date_year`, `company`, `agent`, `country`, `booking_changes`, `assigned_room_type`, `days_in_waiting_list`, `required_car_parking_spaces`, `deposit_type`).
- Kept exact duplicate rows (since no `booking_id` exists) while using `StratifiedGroupKFold` on feature hashes so identical rows never span train and test or CV folds.
- Risk thresholds (`< 0.30` Low, `0.30–0.60` Medium, `>= 0.60` High) and decision threshold (`0.35`) were selected strictly from out-of-fold training predictions.

## Limitations
- No unique `booking_id` is available in the dataset.
- `total_of_special_requests` and `adr` may occasionally be updated after initial booking.
- The holdout split is group-aware random rather than time-based, so performance on future years is untested.
- The model was trained on 2015–2017 arrivals, so predictions for current dates are untested.
- Suggested staff actions are operational suggestions and were not experimentally tested to reduce cancellations.
