import os
from flask import Blueprint, redirect, url_for, session, request
from google_auth_oauthlib.flow import Flow


SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

auth_bp = Blueprint('auth', __name__)


@auth_bp.route('/authorize')
def authorize():
    # Get the absolute path to client_secrets.json
    client_secrets_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'client_secrets.json')
    flow = Flow.from_client_secrets_file(
        client_secrets_path,
        scopes=SCOPES,
        redirect_uri='http://localhost:5000/auth/google/callback'
    )
    authorization_url, state = flow.authorization_url(
        access_type='offline',
        include_granted_scopes='true')
    session['state'] = state
    return redirect(authorization_url)


@auth_bp.route('/auth/google/callback')
def oauth2callback():
    state = session.get('state')
    # Get the absolute path to client_secrets.json
    client_secrets_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'client_secrets.json')
    flow = Flow.from_client_secrets_file(
        client_secrets_path,
        scopes=SCOPES,
        state=state,
        redirect_uri='http://localhost:5000/auth/google/callback'
    )
    flow.fetch_token(authorization_response=request.url)

    credentials = flow.credentials
    session['credentials'] = {
        'token': credentials.token,
        'refresh_token': credentials.refresh_token,
        'token_uri': credentials.token_uri,
        'client_id': credentials.client_id,
        'client_secret': credentials.client_secret,
        'scopes': credentials.scopes
    }
    return redirect(url_for('main.index'))


@auth_bp.route('/logout', methods=['POST'])
def logout():
    session.pop('credentials', None)
    session.pop('state', None)
    return redirect(url_for('main.index'))


@auth_bp.route('/change_user', methods=['POST'])
def change_user():
    # For simplicity, same as logout; triggers re-auth on next action
    session.pop('credentials', None)
    session.pop('state', None)
    return redirect(url_for('auth.authorize'))


