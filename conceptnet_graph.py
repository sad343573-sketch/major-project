import sqlite3

class ConceptNetGraph:
    def __init__(self, db_path='conceptnet_en.db'):
        self.db_path = db_path

    def get_relations(self, start_word, end_word=None, limit=5):
        """
        Query the sqlite db for relations.
        If end_word is None, get top relations from start_word.
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if end_word:
            cursor.execute('''
                SELECT relation, weight FROM relations 
                WHERE start_entity = ? AND end_entity = ?
                ORDER BY weight DESC LIMIT ?
            ''', (start_word, end_word, limit))
        else:
            cursor.execute('''
                SELECT relation, end_entity, weight FROM relations 
                WHERE start_entity = ?
                ORDER BY weight DESC LIMIT ?
            ''', (start_word, limit))
            
        results = cursor.fetchall()
        conn.close()
        return results

    def build_local_graph(self, main_label, related_labels):
        """
        Constructs a small local knowledge graph for the given extracted objects.
        """
        graph_facts = []
        
        # Rel(M-A): Main to Att_Object
        for rel_label in related_labels:
            rels = self.get_relations(main_label, rel_label, limit=1)
            if rels:
                graph_facts.append((main_label, rels[0][0], rel_label))
            else:
                graph_facts.append((main_label, "RelatedTo", rel_label)) # fallback
                
        # Rel(A-A): Att_Object to Att_Object
        for i in range(len(related_labels)):
            for j in range(i+1, len(related_labels)):
                rels = self.get_relations(related_labels[i], related_labels[j], limit=1)
                if rels:
                    graph_facts.append((related_labels[i], rels[0][0], related_labels[j]))
                    
        return graph_facts

    def generate_keywords(self, local_graph):
        """
        Flatten graph into textual keywords
        """
        keywords = []
        for fact in local_graph:
            keywords.append(f"{fact[0]} {fact[1]} {fact[2]}")
        return ", ".join(keywords)

if __name__ == "__main__":
    kg = ConceptNetGraph()
    print("Testing ConceptNet:", kg.get_relations("dog", "frisbee"))
