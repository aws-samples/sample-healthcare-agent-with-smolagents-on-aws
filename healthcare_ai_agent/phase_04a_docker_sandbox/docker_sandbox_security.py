###### PHASE 4A: DOCKER SANDBOX SECURITY IMPLEMENTATION

import docker
import os
import io
from typing import Optional

class DockerSandbox:
    """
    Secure Docker sandbox for code execution
    Implements security constraints: memory limits, CPU limits, no privileges, capability drops
    """
    def __init__(self):
        try:
            self.client = docker.from_env()
            self.container = None
            print("🐳 Docker client initialized")
        except Exception as e:
            print(f"❌ Docker client initialization failed: {e}")
            self.client = None

    def create_container(self):
        """Create secure container with security constraints"""
        if not self.client:
            raise RuntimeError("Docker client not available")
            
        try:
            # Try to use existing image first
            try:
                self.client.images.get("agent-sandbox")
                print("✅ Using existing agent-sandbox image")
            except docker.errors.ImageNotFound:
                print("🔨 Building agent-sandbox image...")
                # Build image inline following SmoLAgents documentation
                dockerfile_content = """FROM python:3.10-slim

# Install smolagents and dependencies
RUN pip install --no-cache-dir smolagents transformers torch

# Set working directory
WORKDIR /app

# Run with limited privileges (nobody user)
USER nobody

# Default command
CMD ["python", "-c", "print('Container ready')"]
"""
                image = self.client.images.build(
                    fileobj=io.BytesIO(dockerfile_content.encode()),
                    tag="agent-sandbox",
                    rm=True,
                    forcerm=True
                )[0]
                print("✅ agent-sandbox image built successfully")

            # Create container with security constraints
            self.container = self.client.containers.run(
                "agent-sandbox",
                command="tail -f /dev/null",  # Keep container running
                detach=True,
                tty=True,
                mem_limit="512m",              # Memory limit
                cpu_quota=50000,               # CPU limit (50% of one core)
                pids_limit=100,                # Process limit
                security_opt=["no-new-privileges"],  # Security options
                cap_drop=["ALL"],              # Drop all capabilities
                environment={
                    "HF_TOKEN": os.getenv("HF_TOKEN", "")
                }
            )
            print("🐳 Secure container created with security constraints")
            
        except Exception as e:
            print(f"❌ Container creation failed: {e}")
            raise

    def run_code(self, code: str) -> Optional[str]:
        """Execute code in secure container"""
        if not self.container:
            self.create_container()

        try:
            # Execute code in container with nobody user
            exec_result = self.container.exec_run(
                cmd=["python", "-c", code],
                user="nobody"
            )
            
            # Return output
            output = exec_result.output.decode() if exec_result.output else None
            print(f"🔒 Code executed in secure sandbox")
            return output
            
        except Exception as e:
            print(f"❌ Secure code execution failed: {e}")
            return None

    def cleanup(self):
        """Clean up Docker resources"""
        if self.container:
            try:
                self.container.stop()
                self.container.remove()
                print("🧹 Docker container cleaned up")
            except Exception as e:
                print(f"⚠️ Cleanup warning: {e}")
            finally:
                self.container = None

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup"""
        self.cleanup()

# Test Docker availability
def test_docker_availability():
    """Test if Docker is available and working"""
    try:
        sandbox = DockerSandbox()
        if sandbox.client:
            print("✅ Docker is available")
            return True
        else:
            print("❌ Docker client not available")
            return False
    except Exception as e:
        print(f"❌ Docker test failed: {e}")
        return False

print("✅ Phase 4A: Docker Sandbox Security Implementation loaded")
print("🔒 Security features: Memory limits, CPU limits, no privileges, capability drops")
print("📋 Usage: Use DockerSandbox() for secure code execution")

# Test Docker on load
docker_available = test_docker_availability()
