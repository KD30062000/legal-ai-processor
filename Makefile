.PHONY: build up down logs clean test setup help

# Variables
COMPOSE_FILE = docker-compose.yml
PROJECT_NAME = rag-legal-processor
DOCKER_IMAGE = rag-legal-processor:latest

help: ## Show this help message
	@echo "RAG Legal Document Processor - Available Commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## Initial setup - create directories and download models
	@echo "🏗️ Setting up RAG Legal Document Processor..."
	mkdir -p uploads outputs vector_store models monitoring/grafana/dashboards nginx/ssl
	@echo "📁 Created necessary directories"
	@echo "⚠️  Note: Models will be downloaded on first startup"

build: ## Build Docker images
	@echo "🔨 Building Docker images..."
	docker-compose build --no-cache

up: ## Start all services
	@echo "🚀 Starting RAG Legal Document Processor..."
	docker-compose up -d
	@echo "✅ Services started!"
	@echo "📊 Application: http://localhost:8000"
	@echo "📈 Monitoring: http://localhost:9090"
	@echo "📊 Grafana: http://localhost:3000 (admin/admin)"

down: ## Stop all services
	@echo "🛑 Stopping all services..."
	docker-compose down

restart: ## Restart all services
	@echo "🔄 Restarting services..."
	docker-compose restart

logs: ## Show logs for all services
	docker-compose logs -f

logs-app: ## Show logs for RAG application only
	docker-compose logs -f rag-app

status: ## Show service status
	docker-compose ps

clean: ## Clean up containers, images, and volumes
	@echo "🧹 Cleaning up..."
	docker-compose down -v --rmi all --remove-orphans
	docker system prune -f
	@echo "✅ Cleanup complete!"

clean-files: ## Clean uploaded and output files
	@echo "🗑️ Cleaning upload and output files..."
	sudo rm -rf uploads/* outputs/*
	@echo "✅ Files cleaned!"

scale-app: ## Scale the RAG application (usage: make scale-app REPLICAS=3)
	docker-compose up -d --scale rag-app=$(REPLICAS)

backup: ## Backup vector database and configurations
	@echo "💾 Creating backup..."
	mkdir -p backups/$(shell date +%Y%m%d_%H%M%S)
	cp -r vector_store backups/$(shell date +%Y%m%d_%H%M%S)/
	cp docker-compose.yml backups/$(shell date +%Y%m%d_%H%M%S)/
	@echo "✅ Backup created in backups/ directory"

test: ## Run basic health checks
	@echo "🔍 Running health checks..."
	@echo "Testing application health endpoint..."
	curl -f http://localhost:8000/health || echo "❌ Application health check failed"
	@echo ""
	@echo "Testing Prometheus..."
	curl -f http://localhost:9090/-/healthy || echo "❌ Prometheus health check failed"
	@echo ""
	@echo "Testing Redis..."
	docker-compose exec redis redis-cli ping || echo "❌ Redis health check failed"
	@echo "✅ Health checks completed"

monitor: ## Open monitoring dashboard
	@echo "📊 Opening monitoring dashboards..."
	@echo "Prometheus: http://localhost:9090"
	@echo "Grafana: http://localhost:3000"
	@echo "Application: http://localhost:8000"

dev-setup: ## Setup for development
	@echo "🛠️ Setting up development environment..."
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm
	@echo "✅ Development setup complete!"

dev-run: ## Run application in development mode
	@echo "🔧 Starting development server..."
	export PYTHONPATH=$$PWD && python main.py

install-models: ## Force download/update of AI models
	@echo "📥 Installing/updating AI models..."
	docker-compose exec rag-app ollama pull llama3.2:3b
	docker-compose exec rag-app ollama pull nomic-embed-text
	@echo "✅ Models updated!"

check-resources: ## Check system resources
	@echo "📊 System Resources:"
	@echo "Memory usage:"
	docker stats --no-stream --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}"
	@echo ""
	@echo "Disk usage:"
	df -h | grep -E "(Filesystem|/dev/)"
	@echo ""
	@echo "Docker space usage:"
	docker system df

performance-test: ## Run performance tests
	@echo "⚡ Running performance tests..."
	@echo "Testing PDF processing endpoint..."
	time curl -X POST -F "file=@test_files/sample.pdf" http://localhost:8000/process-document
	@echo "✅ Performance test completed"

update: ## Update the application
	@echo "🔄 Updating RAG Legal Document Processor..."
	git pull
	docker-compose build --no-cache
	docker-compose up -d
	@echo "✅ Update completed!"

# Development shortcuts
req: ## Update requirements.txt
	pip freeze > requirements.txt

fmt: ## Format Python code
	black . --line-length 88
	isort . --profile black

lint: ## Lint Python code
	flake8 . --max-line-length 88 --extend-ignore E203,W503
	pylint **/*.py

# Quick commands
start: up ## Alias for 'up'
stop: down ## Alias for 'down'
rebuild: clean build up ## Clean, build, and start