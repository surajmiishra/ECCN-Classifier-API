import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer, util
import torch
import ast
import os
import sys

class ECCNClassifier:
    def __init__(self, data_path: str):
        self.data_path = data_path
        # Force CPU to avoid CUDA errors on standard machines
        self.model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        self.df = None
        self.embeddings = None
        self.id_to_desc = {}
        self.id_to_parent = {}
        
        # Load immediately
        self._load_and_process_data()

    def _clean_notes(self, note_str):
        try:
            if pd.isna(note_str): return ""
            if str(note_str).startswith('['):
                return " ".join(ast.literal_eval(note_str))
            return str(note_str)
        except:
            return ""

    def _get_full_hierarchy_text(self, record_id, current_depth=0):
        # Prevent infinite recursion
        if current_depth > 10 or record_id not in self.id_to_desc:
            return ""
        
        current_desc = str(self.id_to_desc[record_id])
        parent_id = self.id_to_parent.get(record_id)
        
        if parent_id and parent_id in self.id_to_desc and parent_id != record_id:
            parent_text = self._get_full_hierarchy_text(parent_id, current_depth + 1)
            return f"{parent_text} {current_desc}"
        
        return current_desc

    def _load_and_process_data(self):
        print(f"Loading dataset from: {self.data_path}")
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"CSV file not found at: {os.path.abspath(self.data_path)}")

        self.df = pd.read_csv(self.data_path)
        
        # Standardize columns
        self.df['derived_ecn_no'] = self.df['derived_ecn_no'].astype(str)
        self.df['parent_ecn'] = self.df['parent_ecn'].astype(str)
        self.df['description_en'] = self.df['description_en'].fillna('')

        # Build Lookups
        self.id_to_desc = pd.Series(self.df.description_en.values, index=self.df.derived_ecn_no).to_dict()
        self.id_to_parent = pd.Series(self.df.parent_ecn.values, index=self.df.derived_ecn_no).to_dict()

        # Create Rich Text
        print("Building hierarchical descriptions...")
        self.df['rich_text'] = self.df.apply(
            lambda row: f"{self._get_full_hierarchy_text(row['derived_ecn_no'])} {self._clean_notes(row['notes'])}", 
            axis=1
        )
        
        # Remove empty rows
        self.df = self.df[self.df['rich_text'].str.strip().str.len() > 0].copy()
        
        print("Generating embeddings...")
        self.embeddings = self.model.encode(
            self.df['rich_text'].tolist(), 
            convert_to_tensor=True,
            show_progress_bar=True
        )
        print("Model loaded and ready.")

    def classify(self, query: str, top_k=1):
        try:
            # Encode query
            query_embedding = self.model.encode(query, convert_to_tensor=True)
            
            # Semantic Search
            cos_scores = util.cos_sim(query_embedding, self.embeddings)[0]
            
            # Get top match
            top_results = torch.topk(cos_scores, k=top_k)
            
            # Extract result
            idx = top_results[1][0].item()
            score = top_results[0][0].item()
            row = self.df.iloc[idx]
            
            return {
                "ecn_number": str(row['ecn_number']),
                "confidence_score": float(score),
                "reasoning": f"Matched definition: {row['rich_text'][:150]}..."
            }
        except Exception as e:
            print(f"Error during classification: {e}")
            raise e