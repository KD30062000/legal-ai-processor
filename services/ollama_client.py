import asyncio
import json
import httpx
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url
        self.client = httpx.AsyncClient(timeout=300.0)
    
    async def close(self):
        """Close the HTTP client to prevent resource leaks"""
        if self.client:
            await self.client.aclose()
        
    async def wait_for_ollama(self, max_retries: int = 30, delay: int = 2):
        """Wait for Ollama service to be ready"""
        for i in range(max_retries):
            try:
                response = await self.client.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    logger.info("✅ Ollama service is ready")
                    return True
            except Exception as e:
                logger.info(f"⏳ Waiting for Ollama... ({i+1}/{max_retries})")
                await asyncio.sleep(delay)
        
        raise RuntimeError("Ollama service failed to start")
    
    async def check_health(self) -> bool:
        """Check if Ollama service is healthy"""
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            return response.status_code == 200
        except:
            return False
    
    async def pull_model(self, model_name: str) -> bool:
        """Pull a model from Ollama registry"""
        try:
            logger.info(f"📥 Pulling model: {model_name}")
            response = await self.client.post(
                f"{self.base_url}/api/pull",
                json={"name": model_name}
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Failed to pull model {model_name}: {e}")
            return False
    
    async def generate_text(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2000
    ) -> str:
        """Generate text using a local model"""
        try:
            messages = []
            
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            messages.append({"role": "user", "content": prompt})
            
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }
            
            response = await self.client.post(
                f"{self.base_url}/api/chat",
                json=payload
            )
            
            if response.status_code == 200:
                result = response.json()
                return result["message"]["content"]
            else:
                logger.error(f"Ollama API error: {response.status_code}")
                return ""
                
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            return ""
    
    async def generate_embeddings(
        self,
        model: str,
        text: str
    ) -> List[float]:
        """Generate embeddings for text"""
        try:
            payload = {
                "model": model,
                "prompt": text
            }
            
            response = await self.client.post(
                f"{self.base_url}/api/embeddings",
                json=payload
            )
            
            if response.status_code == 200:
                result = response.json()
                return result["embedding"]
            else:
                logger.error(f"Ollama embeddings error: {response.status_code}")
                return []
                
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            return []
    
    async def list_models(self) -> List[str]:
        """List available models"""
        try:
            response = await self.client.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models_data = response.json()
                return [model["name"] for model in models_data.get("models", [])]
            return []
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []
    
    async def close(self):
        """Close the HTTP client"""
        await self.client.aclose()