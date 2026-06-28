"""
Fast raw HTTP downloader for ICLR 2024 papers + reviews.
Fetches submissions, then queries replies for each until we have 60 valid papers.
Run: .venv\\Scripts\\python.exe download_papers.py
"""
import json
import time
import sys
import requests
from pathlib import Path

OUT_PATH = Path("data/raw/papers.json")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://api2.openreview.net"
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}
TARGET_VALID_PAPERS = 60

print("=" * 60)
print("ICLR 2024 OpenReview Downloader")
print("=" * 60)

# Fetch a batch of submissions
print("Fetching submission notes...")
submissions = []
offset = 0
limit = 100

while len(submissions) < 150:
    params = {
        'invitation': 'ICLR.cc/2024/Conference/-/Submission',
        'limit': limit,
        'offset': offset
    }
    try:
        r = requests.get(f"{BASE_URL}/notes", params=params, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            print(f"Error fetching submissions: {r.status_code}")
            break
        notes = r.json().get('notes', [])
        if not notes:
            break
        submissions.extend(notes)
        print(f"Fetched {len(submissions)} submissions...")
        offset += limit
        time.sleep(1)
    except Exception as e:
        print(f"Error: {e}")
        break

if not submissions:
    print("No submissions found.")
    sys.exit(1)

print(f"Processing replies for submissions to find papers with reviews...")
valid_papers = []
skipped = 0

for idx, sub in enumerate(submissions):
    paper_id = sub['id']
    title = sub.get('content', {}).get('title', {}).get('value', 'No Title')
    
    # Fetch replies (reviews/decisions)
    try:
        r = requests.get(f"{BASE_URL}/notes", params={'forum': paper_id}, headers=HEADERS, timeout=30)
        if r.status_code == 429:
            print("Rate limited. Waiting 10s...")
            time.sleep(10)
            # retry once
            r = requests.get(f"{BASE_URL}/notes", params={'forum': paper_id}, headers=HEADERS, timeout=30)
            
        if r.status_code != 200:
            print(f"Skipping {paper_id} due to status code {r.status_code}")
            skipped += 1
            continue
            
        replies = r.json().get('notes', [])
        
        # Check for Official_Review and Decision
        reviews = []
        decisions = []
        for rep in replies:
            invs = rep.get('invitations', [])
            # Also check 'invitation' key just in case
            if 'invitation' in rep:
                invs = [rep['invitation']] + invs
                
            is_review = any('Official_Review' in inv for inv in invs)
            is_decision = any('Decision' in inv for inv in invs)
            
            if is_review:
                # Normalise invitation key for the parser
                rep_copy = dict(rep)
                rep_copy['invitation'] = f"ICLR.cc/2024/Conference/Paper{paper_id}/-/Official_Review"
                reviews.append(rep_copy)
            elif is_decision:
                rep_copy = dict(rep)
                rep_copy['invitation'] = f"ICLR.cc/2024/Conference/Paper{paper_id}/-/Decision"
                decisions.append(rep_copy)
        
        if len(reviews) >= 2:
            sub_copy = dict(sub)
            sub_copy['details'] = {'directReplies': reviews + decisions}
            valid_papers.append(sub_copy)
            print(f"[{len(valid_papers)}/{TARGET_VALID_PAPERS}] Paper {paper_id} ({title[:30]}...) has {len(reviews)} reviews and {len(decisions)} decisions.")
        else:
            skipped += 1
            
        if len(valid_papers) >= TARGET_VALID_PAPERS:
            print("Reached target number of valid papers.")
            break
            
        time.sleep(0.5)
    except Exception as e:
        print(f"Error fetching replies for {paper_id}: {e}")
        skipped += 1
        time.sleep(1)

print(f"Found {len(valid_papers)} valid papers. Skipped {skipped} papers.")

# Save to data/raw/papers.json
with open(OUT_PATH, 'w', encoding='utf-8') as f:
    json.dump(valid_papers, f, indent=2, ensure_ascii=False)
print(f"Saved dataset to {OUT_PATH}")
