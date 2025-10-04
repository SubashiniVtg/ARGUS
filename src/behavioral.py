# src/behavioral.py
import sqlite3, os, datetime, json
DB = "outputs/behavior.db"
os.makedirs("outputs", exist_ok=True)

def _conn():
    c = sqlite3.connect(DB, check_same_thread=False)
    c.execute("CREATE TABLE IF NOT EXISTS profiles (id TEXT PRIMARY KEY, user TEXT, typing_stats TEXT, mouse_stats TEXT, created_at TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS samples (id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id TEXT, typing_stats TEXT, mouse_stats TEXT, ts TEXT)")
    c.commit()
    return c

def save_profile(profile_id, user, typing_stats, mouse_stats):
    conn = _conn()
    conn.execute("INSERT OR REPLACE INTO profiles (id,user,typing_stats,mouse_stats,created_at) VALUES (?,?,?,?,?)", 
                 (profile_id, user, json.dumps(typing_stats), json.dumps(mouse_stats), datetime.datetime.utcnow().isoformat()))
    conn.commit(); conn.close()
    return True

def save_sample(profile_id, typing_stats, mouse_stats):
    conn = _conn()
    conn.execute("INSERT INTO samples (profile_id,typing_stats,mouse_stats,ts) VALUES (?,?,?,?)", 
                 (profile_id, json.dumps(typing_stats), json.dumps(mouse_stats), datetime.datetime.utcnow().isoformat()))
    conn.commit(); conn.close()
    return True

def compare_to_profile(profile_id, typing_stats, mouse_stats):
    """Compare simple features (mean inter-key-interval, variance) to stored profile."""
    conn = _conn(); cur = conn.cursor()
    cur.execute("SELECT typing_stats,mouse_stats FROM profiles WHERE id=?", (profile_id,))
    row = cur.fetchone(); conn.close()
    if not row: return {'match': False, 'reason': 'no_profile'}
    p_typing = json.loads(row[0])
    # compute simple z-score on mean IKI
    def mean_iki(s): return s.get('mean_iki', 0.0)
    mean_here = mean_iki(typing_stats); mean_prof = mean_iki(p_typing)
    if mean_prof == 0:
        return {'match': False, 'score': 0.0}
    z = abs(mean_here - mean_prof) / (mean_prof + 1e-8)
    match = z < 0.5
    return {'match': match, 'z': z}
