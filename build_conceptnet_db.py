import csv
import sqlite3
import json
import os
from tqdm import tqdm

DB_PATH = 'conceptnet_en.db'
CSV_PATH = 'assertions.csv'

def build_db():
    print(f"Building ConceptNet SQLite database at {DB_PATH} from {CSV_PATH}...")
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute('''
        CREATE TABLE relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            relation TEXT,
            start_entity TEXT,
            end_entity TEXT,
            weight REAL
        )
    ''')
    
    # Create indices for fast lookup
    cursor.execute('CREATE INDEX idx_start_entity ON relations(start_entity)')
    cursor.execute('CREATE INDEX idx_end_entity ON relations(end_entity)')
    cursor.execute('CREATE INDEX idx_relation ON relations(relation)')

    
    # Open CSV and parse line by line to keep memory footprint low
    batch_size = 100000
    batch = []
    
    # Get total file size for tqdm roughly
    file_size = os.path.getsize(CSV_PATH)
    
    with open(CSV_PATH, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        
        with tqdm(total=file_size, unit='B', unit_scale=True, desc="Processing") as pbar:
            for row in reader:
                # Update progress roughly based on row length
                pbar.update(len('\t'.join(row).encode('utf-8')) + 1)
                
                if len(row) < 5:
                    continue
                
                uri, relation, start, end, metadata_json = row
                
                # We only want English to English relations
                if not start.startswith('/c/en/') or not end.startswith('/c/en/'):
                    continue
                
                try:
                    metadata = json.loads(metadata_json)
                    weight = metadata.get('weight', 1.0)
                except json.JSONDecodeError:
                    weight = 1.0
                
                # Extract words without the pos tag if present e.g /c/en/dog/n -> dog
                start_word = start.split('/')[3] if len(start.split('/')) > 3 else ''
                end_word = end.split('/')[3] if len(end.split('/')) > 3 else ''
                rel_type = relation.split('/')[-1] if len(relation.split('/')) > 2 else ''
                
                if start_word and end_word and rel_type:
                    batch.append((rel_type, start_word, end_word, weight))
                
                if len(batch) >= batch_size:
                    cursor.executemany('''
                        INSERT INTO relations (relation, start_entity, end_entity, weight)
                        VALUES (?, ?, ?, ?)
                    ''', batch)
                    batch = []
                    conn.commit()
            
            # Insert remaining
            if batch:
                cursor.executemany('''
                    INSERT INTO relations (relation, start_entity, end_entity, weight)
                    VALUES (?, ?, ?, ?)
                ''', batch)
                conn.commit()

    conn.close()
    print("Database built successfully.")

if __name__ == '__main__':
    build_db()
