import base64
from typing import List, Dict, Any, Optional
from flask import session
from googleapiclient.discovery import build


def get_gmail_service():
    from google.oauth2.credentials import Credentials
    creds_data = session.get('credentials')
    if not creds_data:
        return None
    creds = Credentials(
        token=creds_data['token'],
        refresh_token=creds_data.get('refresh_token'),
        token_uri=creds_data['token_uri'],
        client_id=creds_data['client_id'],
        client_secret=creds_data['client_secret']
    )
    return build('gmail', 'v1', credentials=creds)


def fetch_emails(service, max_results: int = 5) -> List[Dict[str, Any]]:
    results = service.users().messages().list(userId='me', maxResults=max_results).execute()
    messages = results.get('messages', [])
    emails = []

    for msg in messages:
        msg_data = service.users().messages().get(userId='me', id=msg['id'], format='full').execute()
        payload = msg_data.get('payload', {})
        parts = payload.get('parts', [])
        data = None

        # Get headers for sender and date
        headers = payload.get('headers', [])
        header_map = {h['name']: h.get('value', '') for h in headers}
        sender = header_map.get('From', '')
        date = header_map.get('Date', '')
        subject = header_map.get('Subject', '')

        if parts:
            for part in parts:
                if part.get('mimeType') == 'text/plain':
                    data = part['body'].get('data')
                    break

        if not data:
            data = payload.get('body', {}).get('data')

        if data:
            email_text = base64.urlsafe_b64decode(data).decode('utf-8', errors='ignore')
            # Clean the text by removing HTML tags and extra whitespace
            import re
            clean_text = re.sub(r'<[^>]+>', '', email_text)  # Remove HTML tags
            clean_text = re.sub(r'\s+', ' ', clean_text)  # Replace multiple whitespace with single space
            clean_text = clean_text.strip()
            
            emails.append({
                'id': msg['id'],
                'text': clean_text,
                'sender': sender,
                'date': date,
                'subject': subject
            })
        else:
            emails.append({
                'id': msg['id'],
                'text': '',
                'sender': sender,
                'date': date,
                'subject': subject
            })

    return emails


def list_emails(
    service,
    max_results: int = 20,
    query: Optional[str] = None,
    page_token: Optional[str] = None,
    label_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {'userId': 'me', 'maxResults': max_results}
    if query:
        kwargs['q'] = query
    if page_token:
        kwargs['pageToken'] = page_token
    if label_ids:
        kwargs['labelIds'] = label_ids

    results = service.users().messages().list(**kwargs).execute()
    messages = results.get('messages', [])
    next_token = results.get('nextPageToken')
    items: List[Dict[str, Any]] = []
    for msg in messages:
        full = service.users().messages().get(userId='me', id=msg['id'], format='metadata', metadataHeaders=['Subject','From','Date']).execute()
        headers = full.get('payload', {}).get('headers', [])
        header_map = {h['name']: h.get('value', '') for h in headers}
        items.append({
            'id': msg['id'],
            'snippet': full.get('snippet',''),
            'subject': header_map.get('Subject',''),
            'from': header_map.get('From',''),
            'date': header_map.get('Date','')
        })
    return {'items': items, 'nextPageToken': next_token}


def fetch_email_bodies_by_ids(service, message_ids: List[str]) -> List[str]:
    bodies: List[str] = []
    for mid in message_ids:
        msg_data = service.users().messages().get(userId='me', id=mid, format='full').execute()
        payload = msg_data.get('payload', {})
        parts = payload.get('parts', [])
        data = None
        if parts:
            for part in parts:
                if part.get('mimeType') == 'text/plain':
                    data = part['body'].get('data')
                    break
        if not data:
            data = payload.get('body', {}).get('data')
        if data:
            email_text = base64.urlsafe_b64decode(data).decode('utf-8', errors='ignore')
            bodies.append(email_text)
        else:
            bodies.append('')
    return bodies


