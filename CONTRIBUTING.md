# Contributing to AIKit

Thank you for your interest in contributing to AIKit! This guide will help you set up your development environment and understand the development workflow.

## Prerequisites

Before you begin, ensure you have the following installed on your development machine:

### Required Tools

- **Go**: Version 1.24.4 or later
  - Install from [golang.org](https://golang.org/dl/)
  - Verify installation: `go version`

- **Docker**: Required for building and testing model images
  - Install from [docker.com](https://docs.docker.com/get-docker/)
  - Verify installation: `docker --version`
  - Ensure Docker daemon is running

- **Git**: For version control
  - Most systems have this pre-installed
  - Verify installation: `git --version`

### Optional but Recommended

- **golangci-lint**: For code linting
  - Install: `go install github.com/golangci/golangci-lint/cmd/golangci-lint@latest`
  - Note: The project uses golangci-lint v2 configuration

- **pre-commit**: For automated code quality checks
  - Install: `pip install pre-commit` or `brew install pre-commit`
  - Setup: `pre-commit install` (after cloning the repository)

## Development Environment Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sozercan/aikit.git
cd aikit
```

### 2. Verify Go Dependencies

```bash
go mod download
go mod verify
```

### 3. Set up Pre-commit Hooks (Optional)

```bash
pre-commit install
```

This will automatically run linting and formatting checks before each commit.

## Building AIKit

> [!TIP]
> Build targets default to multi-platform (`linux/amd64,linux/arm64`). For local development, pass your host architecture to speed up builds and avoid multi-platform issues — e.g. `make build-aikit PLATFORMS=linux/amd64`. You should also use the `default` buildx builder (`docker buildx use default`) so that locally built images are available to subsequent builds via the `#syntax=` directive.

### Build the AIKit Binary

```bash
make build-aikit
```

This creates a Docker image with the AIKit binary. You can customize the build with:

```bash
# Build with custom registry and tag
make build-aikit REGISTRY=myregistry TAG=mytag

# Build with custom output type
make build-aikit OUTPUT_TYPE=type=registry
```

**Note**: If you encounter TLS certificate issues during Docker builds (e.g., in sandboxed environments), ensure your Go proxy and Docker environment have proper network access and certificate trust chains configured.

### Build a Test Model

```bash
make build-test-model
```

This builds a test model using the default configuration (`test/aikitfile-llama.yaml`). You can specify a different configuration:

```bash
make build-test-model TEST_FILE=test/aikitfile-phi3.yaml
```

## Testing

### Running Unit Tests

```bash
make test
```

This runs all unit tests with race detection and generates a coverage report.

### Running a Test Model Locally

After building a test model, you can run it locally:

```bash
# CPU-only
make run-test-model

# With GPU support (requires NVIDIA Docker runtime)
make run-test-model-gpu

# Apple Silicon (experimental, requires Podman)
make run-test-model-applesilicon
```

The model will be available at `http://localhost:8080`. You can test it by:

1. **Web UI**: Navigate to `http://localhost:8080/chat`
2. **API**: Send requests to the OpenAI-compatible endpoint:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3.1-8b-instruct",
    "messages": [{"role": "user", "content": "Hello, how are you?"}]
  }'
```

## Code Quality and Linting

### Running the Linter

```bash
# Install golangci-lint v2 (if not already installed)
go install github.com/golangci/golangci-lint/cmd/golangci-lint@latest

# Run linting
export PATH="$(go env GOPATH)/bin:$PATH"
golangci-lint run -v ./... --timeout 5m
```

Note: The project uses golangci-lint v2 configuration. Ensure you have the correct version installed.

### Code Style Guidelines

The project follows standard Go conventions:

- Use `gofmt` for formatting (automatically handled by the linter)
- Follow effective Go guidelines
- Write tests for new functionality
- Add appropriate documentation for exported functions and types

## Development Workflow

### 1. Create a Feature Branch

```bash
git checkout -b feature/your-feature-name
```

### 2. Make Your Changes

- Write code following the project's style guidelines
- Add tests for new functionality
- Update documentation as needed

### 3. Test Your Changes

```bash
# Run unit tests
make test

# Build and test a model locally
make build-test-model
make run-test-model

# Run linting
golangci-lint run -v ./... --timeout 5m
```

### 4. Commit Your Changes

If you have pre-commit hooks installed, they will automatically run. Otherwise, ensure your code passes linting before committing:

```bash
git add .
git commit -m "feat: add your feature description"
```

### 5. Push and Create a Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a pull request through the GitHub interface.

## Adding a pre-made model

Each preset has a model ID that connects its build file to its entry in
[`models/catalog.json`](models/catalog.json). For example, the ID
`llama-3.2-1b-instruct` selects
[`models/llama-3.2-1b-instruct.yaml`](models/llama-3.2-1b-instruct.yaml).
Its catalog entry sets `image` to `llama3.2` and `tag` to `1b`, producing
`ghcr.io/kaito-project/aikit/llama3.2:1b`.

1. Choose a unique ID and copy a preset that uses the same runtime and backend
   to `models/<id>.yaml`. Update the model name, source and checksum. For a
   GGUF model, check that `parameters.model` in the embedded configuration
   matches the downloaded filename.
2. Add the ID as a key in `models/catalog.json` with its image name and tag.
   Check the runtime matrix in [update-models](.github/workflows/update-models.yaml)
   for any platform restrictions that apply to the preset.
3. Check the catalog lookup from the repository root. Replace the example ID
   with yours. The first command should print the image metadata, and the
   second should return a JSON array containing your ID.

   ```bash
   id=llama-3.2-1b-instruct
   bash scripts/parse-models.sh "$id"
   bash scripts/parse-models.sh --models "[\"$id\"]"
   ```

4. Build the preset locally on a supported platform. For example, for Linux
   on amd64 run `make build-test-model TEST_FILE="models/$id.yaml" PLATFORMS=linux/amd64`.
   Follow the [platform-specific testing instructions](#platform-specific-testing)
   to run it and verify that a request using the configured model name works.
5. Update the relevant model listings in the [README](README.md) and
   [pre-made models guide](website/docs/premade-models.md) with the image
   reference, model name and license. Include your test platform and results
   in the pull request.

## Testing Different Model Configurations

AIKit supports various model configurations. Test files are located in the `test/` directory:

- `aikitfile-llama.yaml`: GGUF model (default)
- `aikitfile-llama-cuda.yaml`: CUDA-enabled GGUF model
- `aikitfile-hf.yaml`: Hugging Face model
- `aikitfile-unsloth.yaml`: Fine-tuning configuration
- `aikitfile-diffusers.yaml`: Diffusion model for image generation

The Unsloth Python environment is fully resolved in `pkg/finetune/pylock.toml`. After changing `pkg/finetune/requirements.in`, install the required uv version and regenerate the lock with:

```bash
make update-unsloth-lock
```

The resolution cutoff in `scripts/update-unsloth-lock.sh` is intentionally pinned. Advance it deliberately when updating dependencies, then regenerate the lock.

To test a specific configuration:

```bash
make build-test-model TEST_FILE=test/aikitfile-hf.yaml
make run-test-model
```

## Platform-Specific Testing

### Multi-Platform Builds

```bash
make build-test-model PLATFORMS=linux/amd64,linux/arm64
```

### GPU Testing

Ensure you have NVIDIA Docker runtime installed:

```bash
make build-test-model RUNTIME=cuda
make run-test-model-gpu
```

### Apple Silicon Testing

Use Podman with GPU acceleration:

```bash
make run-test-model-applesilicon
```

## Project Structure

- `cmd/`: Command-line interface code
- `pkg/`: Core library code
  - `aikit/config/`: Configuration parsing
  - `aikit2llb/`: BuildKit LLB conversion
  - `build/`: Build logic and validation
  - `utils/`: Utility functions
- `test/`: Test configurations and fixtures
- `models/`: Model-specific configurations
- `charts/`: Kubernetes Helm charts
- `website/`: Documentation website (Docusaurus)

## Getting Help

- Check existing [Issues](https://github.com/sozercan/aikit/issues) for known problems
- Review the [Documentation](https://sozercan.github.io/aikit/) for detailed usage instructions
- Create a new issue if you encounter problems or have questions

## Release Process

AIKit uses semantic versioning. Version information is managed in:
- `Makefile`: Update the `VERSION` variable
- `charts/aikit/Chart.yaml`: Update `version` and `appVersion`

The release process is automated through GitHub Actions.

Thank you for contributing to AIKit! 🚀
