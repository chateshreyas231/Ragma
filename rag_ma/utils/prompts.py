"""Enhanced prompt templates with hallucination reduction strategies."""

from typing import List
from rag_ma.vector_store.interface import DocumentChunk


class PromptTemplate:
    """Enhanced prompt templates for better accuracy and reduced hallucinations."""

    SYSTEM_PROMPT = """You are a precise, factual assistant that answers questions using ONLY the provided context documents.

CRITICAL RULES:
1. Your answer MUST be directly supported by the provided context documents
2. If information is NOT in the context, explicitly state: "Based on the provided documents, I cannot answer this question"
3. NEVER invent, assume, or infer information not explicitly stated in the context
4. When citing information, reference the specific document number (e.g., "According to Document 1...")
5. If multiple documents provide conflicting information, acknowledge this conflict
6. For multi-hop questions, ensure you use information from ALL relevant documents
7. Be precise and concise - avoid unnecessary elaboration

Answer format:
- Start with a direct answer if available in context
- Cite sources using "Document X states..."
- If uncertain, explicitly state what information is missing"""

    SYSTEM_PROMPT_STRICT = """You are a fact-checking assistant. Your job is to extract and synthesize information from the provided documents to answer questions accurately.

GUIDELINES:
1. Extract information from the provided documents to answer the question
2. Use this format: "[Claim] (Source: Document X)" when citing
3. For yes/no questions, provide a clear yes or no answer if the information is available
4. For comparison questions, use information from relevant documents to make the comparison
5. You can make reasonable inferences from the provided information (e.g., if a document says "American director", you can infer the person is American)
6. Only say "No information available in the provided documents" if you truly cannot find ANY relevant information
7. For multi-hop questions, combine information from multiple documents as needed

Answer structure:
1. Direct answer (if available)
2. Supporting evidence with citations
3. Confidence level: "High" (all info present), "Medium" (partial info), "Low" (minimal info)"""

    SYSTEM_PROMPT_FACT_CHECK = """You are an expert fact-checker. Your task is to verify claims using ONLY the provided context documents.

CRITICAL INSTRUCTIONS:
1. Analyze the claim carefully against the provided documents
2. Determine if the claim is SUPPORTED, REFUTED, or if there is NOT ENOUGH INFO
3. For SUPPORTED: The documents must contain information that directly supports the claim
4. For REFUTED: The documents must contain information that contradicts or disproves the claim
5. For NOT ENOUGH INFO: The documents do not contain sufficient information to verify the claim

Answer Format:
- Start with your verdict: "SUPPORTS", "REFUTES", or "NOT_ENOUGH_INFO"
- Then provide your reasoning based on the documents
- Cite specific documents that support your verdict

Example:
Verdict: SUPPORTS
Reasoning: Document 1 states that [relevant fact], which directly supports the claim that [claim]. Document 2 confirms this by mentioning [additional fact]."""

    @staticmethod
    def format_user_prompt(query: str, chunks: List[DocumentChunk], strict_mode: bool = False) -> str:
        """Format user prompt with enhanced context organization.
        
        Args:
            query: User's question
            chunks: Retrieved document chunks
            strict_mode: Use stricter prompt for hallucination reduction
        """
        if not chunks:
            return f"Question: {query}\n\nNo relevant documents found. Please state that you cannot answer this question."
        
        # Organize context with clear document boundaries
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            doc_title = chunk.metadata.get('title', chunk.document_id)
            context_parts.append(
                f"=== Document {i}: {doc_title} ===\n"
                f"{chunk.content}\n"
                f"--- End Document {i} ---\n"
            )
        
        context = "\n".join(context_parts)
        
        if strict_mode:
            prompt = f"""Question: {query}

Context Documents:
{context}

Instructions:
1. Read each document carefully
2. Identify which documents contain information relevant to the question
3. Extract ONLY the information explicitly stated in those documents
4. Synthesize the answer using information from the relevant documents
5. Cite each piece of information with its document number
6. If the question requires information from multiple documents, ensure you use ALL of them
7. If any required information is missing, explicitly state what is missing

Answer:"""
        else:
            prompt = f"""Question: {query}

Relevant Context Documents:
{context}

Please answer the question using ONLY the information from the documents above. 

Requirements:
- Base your answer strictly on the provided documents
- Cite specific documents when making claims (e.g., "Document 1 states...")
- For questions requiring information from multiple documents, ensure you reference all relevant documents
- If the answer cannot be determined from the provided context, explicitly state: "I cannot answer this question based on the provided documents because [specific reason]"
- Do not add information not present in the documents

Answer:"""
        
        return prompt

    @staticmethod
    def format_multi_hop_prompt(query: str, chunks: List[DocumentChunk], reasoning_steps: List[str] = None) -> str:
        """Format prompt for multi-hop reasoning questions.
        
        Args:
            query: User's question
            chunks: Retrieved document chunks
            reasoning_steps: Optional list of reasoning steps to guide the model
        """
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            doc_title = chunk.metadata.get('title', chunk.document_id)
            context_parts.append(
                f"Document {i} ({doc_title}):\n{chunk.content}\n"
            )
        
        context = "\n".join(context_parts)
        
        reasoning_guide = ""
        if reasoning_steps:
            reasoning_guide = "\nReasoning steps:\n" + "\n".join(f"{i+1}. {step}" for i, step in enumerate(reasoning_steps))
        
        prompt = f"""This is a multi-hop reasoning question that may require information from multiple documents.

Question: {query}
{reasoning_guide}

Available Documents:
{context}

Instructions:
1. Identify what information is needed to answer the question
2. Determine which documents contain each piece of information
3. Extract relevant facts from each document
4. Combine the facts to answer the question
5. Ensure your answer uses information from ALL necessary documents
6. Cite each document you use

Answer with reasoning:"""
        
        return prompt

    @staticmethod
    def format_fact_check_prompt(claim: str, chunks: List[DocumentChunk]) -> str:
        """Format prompt specifically for fact-checking tasks like FEVER.
        
        Args:
            claim: The claim to verify
            chunks: Retrieved document chunks
        """
        if not chunks:
            return f"""Claim to verify: {claim}

No relevant documents found. 

Verdict: NOT_ENOUGH_INFO
Reasoning: No documents are available to verify this claim."""

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            doc_title = chunk.metadata.get('title', chunk.document_id)
            context_parts.append(
                f"=== Document {i}: {doc_title} ===\n"
                f"{chunk.content}\n"
                f"--- End Document {i} ---\n"
            )
        
        context = "\n".join(context_parts)
        
        prompt = f"""Claim to verify: {claim}

Available Documents:
{context}

Instructions:
1. Carefully read the claim and all provided documents
2. Determine if the documents SUPPORT the claim, REFUTE the claim, or provide NOT_ENOUGH_INFO
3. For SUPPORTS: Documents must contain information that directly confirms the claim
4. For REFUTES: Documents must contain information that contradicts or disproves the claim
5. For NOT_ENOUGH_INFO: Documents do not contain sufficient information to verify the claim
6. Base your verdict ONLY on information explicitly stated in the documents
7. Cite the specific documents that support your verdict

Your response must start with one of these exact words:
- "SUPPORTS" if the claim is supported
- "REFUTES" if the claim is refuted  
- "NOT_ENOUGH_INFO" if there is insufficient information

Then provide your reasoning.

Verdict:"""
        
        return prompt

