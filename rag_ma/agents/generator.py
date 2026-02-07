"""Enhanced Generation Agent with answer validation and fact-checking."""

import logging
from typing import List, Tuple, Optional
import re

from openai import OpenAI

from rag_ma.vector_store.interface import DocumentChunk
from rag_ma.utils.prompts import PromptTemplate
from rag_ma.config import OpenAIConfig, LocalModelConfig, GroqConfig, GeminiConfig, HuggingFaceConfig

logger = logging.getLogger(__name__)


class GenerationAgent:
    """Enhanced Generation Agent with hallucination reduction."""

    def __init__(self, openai_config: OpenAIConfig, local_model_config: LocalModelConfig,
                 groq_config: Optional[GroqConfig] = None, gemini_config: Optional[GeminiConfig] = None,
                 huggingface_config: Optional[HuggingFaceConfig] = None):
        """Initialize Enhanced Generation Agent."""
        self.openai_config = openai_config
        self.local_model_config = local_model_config
        self.groq_config = groq_config or GroqConfig()
        self.gemini_config = gemini_config or GeminiConfig()
        self.huggingface_config = huggingface_config or HuggingFaceConfig()
        
        # Determine which provider to use (priority order)
        self.provider = "openai"  # default
        self.use_local = local_model_config.use_local
        
        if self.groq_config.use_groq and self.groq_config.api_key:
            self.provider = "groq"
            try:
                from groq import Groq
                self.groq_client = Groq(api_key=self.groq_config.api_key)
                logger.info(f"Using Groq model: {self.groq_config.model}")
            except ImportError:
                logger.warning("Groq requested but groq package not installed. Install with: pip install groq")
                self.provider = "openai"
            except Exception as e:
                logger.warning(f"Failed to initialize Groq: {e}")
                self.provider = "openai"
        elif self.gemini_config.use_gemini and self.gemini_config.api_key:
            self.provider = "gemini"
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.gemini_config.api_key)
                self.gemini_model = genai.GenerativeModel(self.gemini_config.model)
                logger.info(f"Using Gemini model: {self.gemini_config.model}")
            except ImportError:
                logger.warning("Gemini requested but google-generativeai not installed. Install with: pip install google-generativeai")
                self.provider = "openai"
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
                self.provider = "openai"
        elif self.huggingface_config.use_huggingface and self.huggingface_config.api_key:
            self.provider = "huggingface"
            self.hf_api_key = self.huggingface_config.api_key
            self.hf_model = self.huggingface_config.model
            logger.info(f"Using HuggingFace model: {self.hf_model}")
        elif self.use_local:
            self.provider = "ollama"
            try:
                import requests
                self.ollama_base_url = local_model_config.ollama_base_url
                self.ollama_model = local_model_config.ollama_model
                logger.info(f"Using local Ollama model: {self.ollama_model}")
            except ImportError:
                logger.warning("Local model requested but requests not available.")
                self.provider = "openai"
        else:
            self.provider = "openai"
            self.client = OpenAI(api_key=openai_config.api_key)
            logger.info(f"Using OpenAI model: {openai_config.model}")

    def generate(
        self, 
        query: str, 
        chunks: List[DocumentChunk], 
        stream: bool = False,
        strict_mode: bool = True,
        validate_answer: bool = True,
        multi_hop: bool = False,
        fact_check: bool = False
    ) -> Tuple[str, List[DocumentChunk]]:
        """Generate answer with enhanced hallucination reduction.
        
        Args:
            query: User query
            chunks: Retrieved document chunks
            stream: Whether to stream response
            strict_mode: Use strict prompt template
            validate_answer: Validate answer against sources
            multi_hop: Whether this is a multi-hop question requiring multiple documents
            fact_check: Whether this is a fact-checking task (FEVER-style)
            
        Returns:
            Tuple of (answer, sources)
        """
        if not chunks:
            logger.warning("No chunks provided for generation")
            if fact_check:
                return "NOT_ENOUGH_INFO: No documents available to verify this claim.", []
            return "I don't have enough information in the knowledge base to answer this question.", []

        logger.debug(f"Generating answer for query: {query[:50]}... with {len(chunks)} chunks")

        # Format prompt - use fact-check, multi-hop, or standard prompt
        if fact_check:
            # Extract claim from query (remove "Is this claim true: " prefix if present)
            claim = query.replace("Is this claim true: ", "").replace("Verify this claim: ", "").strip()
            user_prompt = PromptTemplate.format_fact_check_prompt(claim, chunks)
            system_prompt = PromptTemplate.SYSTEM_PROMPT_FACT_CHECK
        elif multi_hop:
            user_prompt = PromptTemplate.format_multi_hop_prompt(query, chunks)
            system_prompt = PromptTemplate.SYSTEM_PROMPT_STRICT if strict_mode else PromptTemplate.SYSTEM_PROMPT
        else:
            user_prompt = PromptTemplate.format_user_prompt(query, chunks, strict_mode=strict_mode)
            system_prompt = PromptTemplate.SYSTEM_PROMPT_STRICT if strict_mode else PromptTemplate.SYSTEM_PROMPT

        # Route to appropriate provider
        if self.provider == "groq":
            answer = self._generate_groq(system_prompt, user_prompt)
        elif self.provider == "gemini":
            answer = self._generate_gemini(system_prompt, user_prompt)
        elif self.provider == "huggingface":
            answer = self._generate_huggingface(system_prompt, user_prompt)
        elif self.provider == "ollama":
            answer = self._generate_local(system_prompt, user_prompt)
        else:
            answer = self._generate_openai(system_prompt, user_prompt, stream)

        # Validate answer against sources
        if validate_answer:
            answer, validated_chunks = self._validate_answer(answer, chunks, query)
            chunks = validated_chunks
        else:
            validated_chunks = chunks

        logger.info(f"Generated answer (length: {len(answer)} characters)")
        return answer, validated_chunks

    def _validate_answer(self, answer: str, chunks: List[DocumentChunk], query: str) -> Tuple[str, List[DocumentChunk]]:
        """Validate answer against sources to reduce hallucinations.
        
        Returns:
            Tuple of (validated_answer, used_chunks)
        """
        # Don't validate if answer explicitly says no information
        if "no information available" in answer.lower() or "cannot answer" in answer.lower():
            return answer, chunks
        
        # Extract claims from answer (simplified - can use LLM for better extraction)
        claims = self._extract_claims(answer)
        
        # If no claims extracted, assume answer is valid if chunks exist
        if not claims:
            return answer, chunks
        
        # Check which chunks support each claim
        supporting_chunks = []
        for claim in claims:
            for chunk in chunks:
                if self._claim_supported(claim, chunk.content):
                    if chunk not in supporting_chunks:
                        supporting_chunks.append(chunk)
        
        # More lenient validation: only warn if less than 50% support (was 70%)
        # And only if we have multiple claims
        if len(claims) > 1 and len(supporting_chunks) < len(claims) * 0.5:
            answer = f"{answer}\n\n[Note: Some information may not be fully supported by the provided documents]"
            logger.warning(f"Answer validation: Only {len(supporting_chunks)}/{len(claims)} claims fully supported")
        
        # Return all chunks if we have supporting chunks, otherwise return all chunks anyway
        # (don't filter out chunks - let the answer stand)
        return answer, chunks

    def _extract_claims(self, answer: str) -> List[str]:
        """Extract factual claims from answer.
        
        Simplified version - for better results, use:
        - LLM-based claim extraction
        - Dependency parsing
        - Semantic role labeling
        """
        # Split by sentences and filter factual statements
        sentences = re.split(r'[.!?]+', answer)
        claims = [s.strip() for s in sentences if len(s.strip()) > 10 and not s.strip().startswith('According')]
        return claims[:5]  # Top 5 claims

    def _claim_supported(self, claim: str, source_text: str) -> bool:
        """Check if a claim is supported by source text.
        
        Uses keyword overlap as a simple heuristic.
        For better results, use semantic similarity or LLM-based verification.
        """
        claim_words = set(claim.lower().split())
        source_words = set(source_text.lower().split())
        
        # Remove stop words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being'}
        claim_words -= stop_words
        source_words -= stop_words
        
        if not claim_words:
            return False
        
        overlap = len(claim_words & source_words)
        return overlap >= len(claim_words) * 0.3  # At least 30% word overlap

    def _generate_openai(self, system_prompt: str, user_prompt: str, stream: bool = False) -> str:
        """Generate answer using OpenAI API with optimized parameters."""
        try:
            response = self.client.chat.completions.create(
                model=self.openai_config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,  # Zero temperature for maximum determinism and factuality
                max_tokens=500,    # Limit length to reduce hallucination
                top_p=0.9,        # Nucleus sampling for better quality
                frequency_penalty=0.1,  # Reduce repetition
                presence_penalty=0.1,   # Encourage diversity
                stream=stream,
            )

            if stream:
                answer = ""
                for chunk in response:
                    if chunk.choices[0].delta.content:
                        answer += chunk.choices[0].delta.content
                return answer
            else:
                return response.choices[0].message.content

        except Exception as e:
            logger.error(f"Error generating answer with OpenAI: {e}")
            raise

    def _generate_local(self, system_prompt: str, user_prompt: str) -> str:
        """Generate answer using local Ollama model."""
        import requests

        try:
            full_prompt = f"{system_prompt}\n\n{user_prompt}"

            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,  # Deterministic
                        "num_predict": 500,  # Limit tokens
                    }
                },
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
            return result.get("response", "Error generating response")

        except Exception as e:
            logger.error(f"Error generating answer with local model: {e}")
            raise
    
    def _generate_groq(self, system_prompt: str, user_prompt: str) -> str:
        """Generate answer using Groq API (very fast, free tier)."""
        try:
            response = self.groq_client.chat.completions.create(
                model=self.groq_config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=500,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Error generating answer with Groq: {e}")
            raise
    
    def _generate_gemini(self, system_prompt: str, user_prompt: str) -> str:
        """Generate answer using Google Gemini API (free tier)."""
        try:
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            response = self.gemini_model.generate_content(
                full_prompt,
                generation_config={
                    "temperature": 0.0,
                    "max_output_tokens": 500,
                }
            )
            return response.text
        except Exception as e:
            logger.error(f"Error generating answer with Gemini: {e}")
            raise
    
    def _generate_huggingface(self, system_prompt: str, user_prompt: str) -> str:
        """Generate answer using HuggingFace Inference API (free tier)."""
        import requests
        
        try:
            API_URL = f"https://api-inference.huggingface.co/models/{self.hf_model}"
            headers = {"Authorization": f"Bearer {self.hf_api_key}"}
            
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            
            response = requests.post(
                API_URL,
                headers=headers,
                json={"inputs": full_prompt},
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            # Handle different response formats
            if isinstance(result, list) and len(result) > 0:
                if "generated_text" in result[0]:
                    return result[0]["generated_text"]
                elif "text" in result[0]:
                    return result[0]["text"]
            elif isinstance(result, dict):
                if "generated_text" in result:
                    return result["generated_text"]
                elif "text" in result:
                    return result["text"]
            
            # Fallback: return first text found
            return str(result)
        except Exception as e:
            logger.error(f"Error generating answer with HuggingFace: {e}")
            raise

