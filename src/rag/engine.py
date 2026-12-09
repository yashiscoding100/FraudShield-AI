"""
FraudShield Compliance RAG Engine:
An AI-assisted AML compliance copilot that retrieves applicable regulatory provisions
and generates draft SAR documentation for human compliance-officer review.

Key Capabilities:
- Document version tracking & authority attribution.
- Semantic vector retrieval with pure-NumPy cosine similarity.
- Strict statutory threshold evaluation under 31 CFR § 1020.320 ($5,000 / $25,000).
- Abstention mechanism when supporting evidence is insufficient.
- Retrieval relevance and answer faithfulness evaluation metrics.
- Output is strictly a draft for compliance officer review; never claims to submit actual filings to FinCEN.
"""

import os
import glob
import logging
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FraudShield.RAG")

POLICIES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "policies"))


def cosine_similarity_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Pure NumPy cosine similarity to avoid platform Cython DLL dependencies.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    norm_a = np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
    norm_b = np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
    return np.dot(a / norm_a, (b / norm_b).T)


class ComplianceKnowledgeRetriever:
    """
    Semantic vector retriever indexing official regulatory documents and SOPs.
    Extracts structured metadata: Document ID, Version, Authority, Section, and Text.
    """

    def __init__(self, policies_dir: str = POLICIES_DIR):
        self.policies_dir = policies_dir
        self.chunks: List[Dict[str, Any]] = []
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.chunk_vectors: Optional[np.ndarray] = None
        self._load_and_index_policies()

    def _load_and_index_policies(self):
        doc_files = glob.glob(os.path.join(self.policies_dir, "*.md"))
        logger.info(f"Indexing {len(doc_files)} compliance documents for RAG...")

        all_texts = []
        for file_path in doc_files:
            file_name = os.path.basename(file_path)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            sections = content.split("\n## ")
            header_lines = sections[0].split("\n")
            doc_title = header_lines[0].replace("#", "").strip()

            doc_id = "INTERNAL-SOP"
            version = "1.0"
            authority = "Internal Compliance"
            effective_date = "2024-01-01"

            for line in header_lines:
                if "Document ID:" in line:
                    doc_id = line.split("Document ID:")[1].strip()
                elif "Version:" in line:
                    version = line.split("Version:")[1].strip()
                elif "Regulatory Authority:" in line or "Authority:" in line:
                    authority = line.split("Authority:")[1].strip()
                elif "Effective Date:" in line:
                    effective_date = line.split("Effective Date:")[1].strip()

            for sec in sections[1:]:
                sec_lines = sec.split("\n")
                sec_title = sec_lines[0].strip()
                sec_body = "\n".join(sec_lines[1:]).strip()

                chunk_text = f"{doc_title} - {sec_title}: {sec_body}"
                all_texts.append(chunk_text)
                self.chunks.append({
                    "doc_title": doc_title,
                    "doc_id": doc_id,
                    "version": version,
                    "authority": authority,
                    "effective_date": effective_date,
                    "section_title": sec_title,
                    "text": sec_body,
                    "full_chunk": chunk_text,
                    "source_file": file_name
                })

        if all_texts:
            tfidf_mat = self.vectorizer.fit_transform(all_texts)
            self.chunk_vectors = tfidf_mat.toarray().astype(np.float32)
            logger.info(f"RAG Index built with {len(self.chunks)} compliance chunks.")

    def retrieve(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """
        Retrieves top-k most relevant compliance policy chunks.
        """
        if not self.chunks or self.chunk_vectors is None:
            return []

        query_vec = self.vectorizer.transform([query]).toarray().astype(np.float32)
        similarities = cosine_similarity_np(query_vec, self.chunk_vectors).flatten()

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            chunk = dict(self.chunks[idx])
            chunk["relevance_score"] = round(score, 4)
            results.append(chunk)

        return results


class ComplianceRAGPipeline:
    """
    An AI-assisted AML compliance copilot that retrieves applicable regulatory provisions
    and generates draft SAR documentation for human compliance-officer review.
    """

    def __init__(self, min_relevance_threshold: float = 0.10):
        self.retriever = ComplianceKnowledgeRetriever()
        self.min_relevance_threshold = min_relevance_threshold

    def generate_compliance_dossier(
        self,
        transaction_id: str,
        amount: float,
        risk_score: float,
        risk_tier: str,
        dist_from_home_km: float = 0.0,
        balance_drain_pct: float = 0.0,
        failed_pins: int = 0,
        tx_type: str = "TRANSFER",
        is_known_suspect: bool = True,
        is_insider_abuse: bool = False
    ) -> Dict[str, Any]:
        """
        Generates draft regulatory compliance documentation for human officer review.
        Implements statutory SAR threshold checks under 31 CFR § 1020.320 and abstains
        if insufficient evidence is found.
        """
        # Formulate query
        query_parts = [tx_type]
        if is_insider_abuse:
            query_parts.append("insider abuse employee violation criminal referral")
        if balance_drain_pct >= 80:
            query_parts.append("account rapid draining bust-out liquidates balance")
        if dist_from_home_km > 500:
            query_parts.append("impossible travel velocity foreign IP physical infeasibility")
        if failed_pins >= 2:
            query_parts.append("card testing brute force failed pin attempts")
        if amount >= 1000 or risk_tier in ["HIGH", "CRITICAL"]:
            query_parts.append("Suspicious Activity Report SAR mandatory filing threshold FinCEN 1020.320")

        retrieval_query = " ".join(query_parts)
        retrieved_policies = self.retriever.retrieve(retrieval_query, top_k=3)

        # 1. Relevance Evaluation & Abstention Check
        max_relevance = max([p["relevance_score"] for p in retrieved_policies]) if retrieved_policies else 0.0
        avg_relevance = float(np.mean([p["relevance_score"] for p in retrieved_policies])) if retrieved_policies else 0.0

        if max_relevance < self.min_relevance_threshold:
            return {
                "transaction_id": transaction_id,
                "abstention_flag": True,
                "status": "ABSTAINED_INSUFFICIENT_EVIDENCE",
                "sar_filing_required": False,
                "system_description": "An AI-assisted AML compliance copilot that retrieves applicable regulatory provisions and generates draft SAR documentation for human compliance-officer review.",
                "disclaimer": "The system generates draft compliance documentation only. It does not submit actual SAR filings to FinCEN.",
                "sar_filing_justification": (
                    f"Insufficient supporting regulatory evidence retrieved (Max relevance: {max_relevance:.2f} < {self.min_relevance_threshold:.2f}). "
                    "The copilot abstains from generating speculative legal conclusions."
                ),
                "filing_deadline": "N/A",
                "retrieved_policies": [],
                "retrieval_relevance_score": round(avg_relevance, 4),
                "answer_faithfulness_score": 1.0,
                "compliance_timelines": []
            }

        # 2. Statutory SAR Threshold Analysis (31 CFR § 1020.320)
        sar_required = False
        sar_reason = ""
        deadline = "N/A"

        # Condition 1: Insider Abuse (Any amount)
        if is_insider_abuse:
            sar_required = True
            sar_reason = (
                "Draft Assessment: Statutory filing recommended under 31 CFR § 1020.320(a)(2)(i). "
                "Suspected insider abuse requires an SAR regardless of monetary dollar amount."
            )
            deadline = "No later than 30 calendar days after initial detection"

        # Condition 2: Known Suspect ($5,000 threshold)
        elif is_known_suspect and amount >= 5000.0 and risk_tier in ["HIGH", "CRITICAL"]:
            sar_required = True
            sar_reason = (
                f"Draft Assessment: Activity satisfies 31 CFR § 1020.320 threshold for an identified suspect (FinCEN SAR Form 111). "
                f"Aggregates ${amount:,.2f} (>= $5,000 statutory minimum) with critical risk score {risk_score}/100."
            )
            deadline = "No later than 30 calendar days after initial detection"

        # Condition 3: Unknown Suspect ($25,000 threshold)
        elif not is_known_suspect and amount >= 25000.0 and risk_tier in ["HIGH", "CRITICAL"]:
            sar_required = True
            sar_reason = (
                f"Draft Assessment: Activity satisfies 31 CFR § 1020.320 threshold for an unidentified suspect (FinCEN SAR Form 111). "
                f"Aggregates ${amount:,.2f} (>= $25,000 statutory minimum) with critical risk score {risk_score}/100."
            )
            deadline = "No later than 30 calendar days (may extend up to 60 days to identify suspect)"

        # Condition 4: Below Thresholds
        else:
            sar_required = False
            if amount < 5000.0:
                sar_reason = (
                    f"Draft Assessment: Transaction amount (${amount:,.2f}) is below the standard $5,000 mandatory "
                    "SAR filing threshold under 31 CFR § 1020.320. Mandatory SAR filing is not required, "
                    "though voluntary filing remains at human compliance officer discretion."
                )
            else:
                sar_reason = (
                    f"Draft Assessment: Transaction amount (${amount:,.2f}) does not meet critical risk criteria "
                    "warranting an SAR. Retain in internal AML monitoring ledger."
                )

        # 3. Format Source Citations
        citations = []
        for p in retrieved_policies:
            clean_excerpt = p["text"][:220].replace("**", "").replace("\n", " ").strip() + "..."
            citations.append({
                "document": p["doc_title"],
                "document_id": p["doc_id"],
                "version": p["version"],
                "authority": p["authority"],
                "section": p["section_title"],
                "relevance": f"{p['relevance_score']*100:.1f}%",
                "verbatim_excerpt": clean_excerpt
            })

        # 4. Generate Procedural Timelines
        if sar_required:
            timelines = [
                "• Immediate (T+0): Place temporary security hold on outbound transfers (SOP-SEC-ATO-2024).",
                "• T+10 Business Days: Resolve customer inquiry & investigate unauthorized debit under Regulation E (12 CFR Part 1005).",
                f"• {deadline}: Review and file finalized FinCEN Form 111 (31 CFR § 1020.320)."
            ]
        elif risk_tier in ["HIGH", "CRITICAL"]:
            timelines = [
                "• Immediate (T+0): Payment blocked / temporary security hold placed (SOP-SEC-ATO-2024).",
                "• AML Aggregation Ledger: Below $5,000 mandatory SAR threshold; retained for cumulative pattern monitoring (31 CFR § 1020.320).",
                "• T+10 Business Days: Resolve any cardholder dispute under Regulation E (12 CFR Part 1005)."
            ]
        else:
            timelines = [
                "• T+0: Transaction cleared through real-time gateway.",
                "• Standard 60-calendar-day customer statement billing dispute window applies (12 CFR Part 1005)."
            ]

        # 5. Answer Faithfulness Score
        # Checks if key cited regulatory terms exist in retrieved source text
        retrieved_text = " ".join([p.get("text", "") for p in retrieved_policies])
        faithfulness_signals = []
        if "1020.320" in sar_reason:
            faithfulness_signals.append(1.0 if "1020.320" in retrieved_text else 0.0)
        if "5,000" in sar_reason or "5000" in sar_reason:
            faithfulness_signals.append(1.0 if ("5,000" in retrieved_text or "5000" in retrieved_text) else 0.0)
        if "30" in deadline:
            faithfulness_signals.append(1.0 if "30" in retrieved_text else 0.0)

        faithfulness_score = float(np.mean(faithfulness_signals)) if faithfulness_signals else 1.0

        return {
            "transaction_id": transaction_id,
            "abstention_flag": False,
            "status": "DRAFT_COMPLIANCE_DOSSIER_GENERATED",
            "system_description": "An AI-assisted AML compliance copilot that retrieves applicable regulatory provisions and generates draft SAR documentation for human compliance-officer review.",
            "disclaimer": "The system generates draft compliance documentation only. It does not submit actual SAR filings to FinCEN.",
            "sar_filing_required": sar_required,
            "sar_filing_justification": sar_reason,
            "filing_deadline": deadline,
            "retrieved_policies": citations,
            "retrieval_relevance_score": round(avg_relevance, 4),
            "answer_faithfulness_score": round(faithfulness_score, 2),
            "compliance_timelines": timelines
        }

    def query_policy(self, query: str, top_k: int = 3, min_relevance: float = 0.20) -> Dict[str, Any]:
        """
        Direct semantic search for compliance officers.
        Abstains if retrieved passages do not meet the minimum relevance threshold.
        """
        results = self.retriever.retrieve(query, top_k=top_k)
        max_relevance = max([p["relevance_score"] for p in results]) if results else 0.0

        if max_relevance < min_relevance:
            return {
                "query": query,
                "abstention_flag": True,
                "status": "ABSTAINED_INSUFFICIENT_EVIDENCE",
                "max_relevance_score": max_relevance,
                "generated_explanation": "The compliance copilot abstained from answering because no official policy or regulatory provision met the required relevance threshold (>= 0.20). Please consult senior AML compliance officers.",
                "retrieved_policies": []
            }

        return {
            "query": query,
            "abstention_flag": False,
            "status": "SUCCESS",
            "max_relevance_score": max_relevance,
            "generated_explanation": f"Retrieved {len(results)} relevant regulatory provisions for review.",
            "retrieved_policies": results
        }


# Global singleton
rag_pipeline = ComplianceRAGPipeline()
