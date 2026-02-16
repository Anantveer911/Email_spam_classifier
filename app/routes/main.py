from flask import Blueprint, session, jsonify, redirect, url_for, render_template, request, current_app

from app.services.gmail_service import get_gmail_service, fetch_emails, list_emails, fetch_email_bodies_by_ids
from app.services.ml_service import predict_spam_lstm_raw_probs, predict_spam_ml, get_all_model_probabilities


main_bp = Blueprint('main', __name__)


@main_bp.route('/')
def index():
    logged_in = 'credentials' in session
    if logged_in:
        return render_template('index.html', logged_in=True)
    return render_template('dashboard.html', logged_in=False)


@main_bp.route('/fetch_and_classify')
def fetch_and_classify():
    service = get_gmail_service()
    if service is None:
        return redirect(url_for('auth.authorize'))

    # Fetch 12 emails instead of 5
    emails = fetch_emails(service, max_results=12)
    
    # Extract just the text for ML processing
    email_texts = [email['text'] for email in emails]
    
    # Get all model probabilities
    all_probabilities = get_all_model_probabilities(email_texts)
    ml_results = predict_spam_ml(email_texts)

    combined_results = []
    for i, email in enumerate(emails):
        combined_results.append({
            'id': email['id'],
            'email_text_preview': email['text'][:200],
            'sender': email['sender'],
            'date': email['date'],
            'subject': email['subject'],
            'lstm_spam_probability': float(all_probabilities['lstm'][i]),
            'naive_bayes_probability': float(all_probabilities['naive_bayes'][i]),
            'random_forest_probability': float(all_probabilities['random_forest'][i]),
            'meta_model_probability': float(all_probabilities['meta_model'][i]),
            'final_prediction': ml_results[i]
        })
    return jsonify(combined_results)


@main_bp.route('/emails')
def emails():
    service = get_gmail_service()
    if service is None:
        return jsonify({'error': 'not_authenticated'}), 401

    # Optional filters: count, from, to
    count = request.args.get('count', default='20')
    q = []
    date_from = request.args.get('from')
    date_to = request.args.get('to')
    sort = request.args.get('sort')  # date_asc | date_desc (default Gmail API is newest first)
    most = request.args.get('most', default='recent')  # recent | oldest
    page_token = request.args.get('pageToken')
    search = request.args.get('q')
    labels = request.args.get('labels')  # comma-separated
    if date_from:
        q.append(f"after:{date_from}")
    if date_to:
        q.append(f"before:{date_to}")
    if search:
        q.append(search)
    query = ' '.join(q) if q else None

    try:
        max_results = max(1, min(100, int(count)))
    except ValueError:
        max_results = 20

    label_ids = [l.strip() for l in labels.split(',')] if labels else None
    resp = list_emails(service, max_results=max_results, query=query, page_token=page_token, label_ids=label_ids)

    # Optional client-side sort directive (Gmail returns newest first). If user asks oldest first, reverse.
    items = resp['items']
    if most == 'oldest':
        items = list(reversed(items))
    return jsonify({'items': items, 'nextPageToken': resp.get('nextPageToken')})


@main_bp.route('/classify', methods=['POST'])
def classify_selected():
    service = get_gmail_service()
    if service is None:
        return jsonify({'error': 'not_authenticated'}), 401

    data = request.get_json(silent=True) or {}
    ids = data.get('ids') or []
    if not ids:
        return jsonify({'error': 'no_ids'}), 400

    bodies = fetch_email_bodies_by_ids(service, ids)
    lstm_results = predict_spam_lstm_raw_probs(bodies)
    ml_results = predict_spam_ml(bodies)

    combined_results = []
    for i, text in enumerate(bodies):
        combined_results.append({
            'id': ids[i],
            'email_text_preview': text[:200],
            'lstm_spam_probability': float(lstm_results[i]),
            'final_prediction': ml_results[i]
        })
    return jsonify(combined_results)



@main_bp.route('/dashboard')
def dashboard():
    # Explicit dashboard route if user navigates directly
    logged_in = 'credentials' in session
    if logged_in:
        return redirect(url_for('main.index'))
    return render_template('dashboard.html', logged_in=False)


@main_bp.route('/metrics')
def metrics():
    # Serve precomputed metrics JSON for charts
    import json
    import os
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    metrics_path = os.path.join(base_dir, 'app', 'static', 'metrics', 'metrics.json')
    if not os.path.exists(metrics_path):
        return jsonify({'error': 'metrics_not_found', 'message': 'Run metrics_plot.py to generate metrics.'}), 404
    try:
        with open(metrics_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': 'metrics_load_failed', 'message': str(e)}), 500

