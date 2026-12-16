---
name: terraform
description: Use when writing, modifying, validating, planning, or applying Terraform code. Triggers on "terraform apply", "terraform plan", "write terraform", "provision infra", "deploy container app", "GPU deployment", or infrastructure errors like "unsupported block type" and "resource not available in region".
---

# Terraform

## Overview

Terraform automates infrastructure provisioning across cloud providers. This skill enforces **official best practices** from [terraform-best-practices.com](https://www.terraform-best-practices.com/) and HashiCorp, with additional **SMARTGEN-specific governance rules** for our use cases.

**Core principle:** Infrastructure as Code must be safe, maintainable, and verifiable.

---

# ✅ UNIVERSAL BEST PRACTICES

These practices apply to Terraform projects everywhere.

## ⛔ CRITICAL: Plan-Before-Apply Workflow

```
terraform fmt  → terraform validate → terraform plan → [REVIEW] → terraform apply
```

**Non-negotiable sequence:**
1. **`terraform fmt`** — Standardize code formatting (consistency)
2. **`terraform validate`** — Check syntax locally (fast feedback)
3. **`terraform plan -out=tfplan`** — Preview changes (save to file)
4. **Review plan output** — Confirm additions, deletions, modifications
5. **Wait for user confirmation** — Never auto-apply
6. **`terraform apply tfplan`** — Apply approved changes

**Why this matters:**
- `terraform fmt` catches formatting issues early
- `terraform validate` prevents wasted time on syntax errors (runs locally, no API calls)
- Saving plan to file prevents accidental parameter changes between plan and apply
- Review prevents silent resource deletion

## Code Structure Best Practices

### File Organization

Every Terraform module MUST have this structure:

```
infra/
  module-name/
    main.tf           # Resource definitions, modules, data sources
    variables.tf      # Input variable declarations (always include description)
    outputs.tf        # Output value definitions
    versions.tf       # Terraform and provider version requirements ← CRITICAL
    terraform.tfvars  # (GITIGNORED) Actual variable values
```

**Why versions.tf is critical:**
Reproducibility depends on pinned provider versions. Without it, `terraform apply` on different dates could use different provider versions with breaking changes.

**versions.tf example:**
```hcl
terraform {
  required_version = ">= 1.6"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.90"  # Pin to 3.x, but allow 3.90+
    }
  }
}

provider "azurerm" {
  features {}
}
```

### Resource Naming Conventions

**Universal rules (from terraform-best-practices.com):**

1. **Use underscores, not dashes** (in resource names, variables, outputs)
   ```hcl
   ❌ BAD:  resource "aws_route_table" "public-routes"
   ✅ GOOD: resource "aws_route_table" "public"
   ```

2. **Lowercase letters and numbers only**
   ```hcl
   ❌ BAD:  resource "azurerm_resource_group" "MainRG"
   ✅ GOOD: resource "azurerm_resource_group" "main"
   ```

3. **Use singular nouns, not plural**
   ```hcl
   ❌ BAD:  resource "azurerm_virtual_machines" "app"
   ✅ GOOD: resource "azurerm_virtual_machine" "app"
   ```

4. **No redundancy in resource names** (don't repeat resource type)
   ```hcl
   ❌ BAD:  resource "aws_security_group" "security_group_web"
   ✅ GOOD: resource "aws_security_group" "web"
   ```

5. **Use `"this"` only for single-resource modules**
   ```hcl
   # OK if module creates exactly one resource
   resource "azurerm_storage_account" "this"

   # If multiple resources, be descriptive
   resource "azurerm_storage_account" "app"
   resource "azurerm_storage_account" "logs"
   ```

### Variable Documentation (REQUIRED)

**Every variable MUST have a description.** This is non-negotiable for documentation generation and code clarity.

**Required order:** `description`, `type`, `default`, `validation`

**Example:**
```hcl
variable "container_image" {
  description = "Full URI of container image. Use exact digest, not 'latest'."
  type        = string
  default     = "acrsgdevmlflow.azurecr.io/patronus-vllm:latest"

  validation {
    condition     = can(regex("^[a-zA-Z0-9\\-\\.]+\\.azurecr\\.io/.+(@sha256:|:)[a-zA-Z0-9]+$", var.container_image))
    error_message = "Must be full ACR URI with tag or digest (no 'latest')."
  }
}

variable "enable_gpu" {
  description = "Whether to enable GPU nodes in the cluster."
  type        = bool
  default     = false
  nullable    = false  # ← Use when null should be rejected
}

variable "tags" {
  description = "Tags to apply to all resources. Always include 'project' and 'environment'."
  type        = map(string)
  default = {
    project     = "smartgen"
    environment = "dev"
  }
}
```

### Output Naming Pattern

**Pattern:** `{name}_{type}_{attribute}`

```hcl
❌ BAD:
output "cluster" { value = azurerm_kubernetes_cluster.main.name }

✅ GOOD:
output "cluster_name_string_value" {
  description = "Name of the AKS cluster"
  value       = azurerm_kubernetes_cluster.main.name
}

output "cluster_id_string_value" {
  description = "ID of the AKS cluster"
  value       = azurerm_kubernetes_cluster.main.id
}

output "worker_nodes_list_object" {
  description = "Worker node pool configurations"
  value       = azurerm_kubernetes_cluster_node_pool.workers[*]
}
```

### Tag Standardization

Apply consistent tags to ALL resources:

```hcl
locals {
  common_tags = {
    project     = "smartgen"
    environment = var.environment  # dev, staging, prod
    component   = var.component    # patronus, mlflow, etc
    managed_by  = "terraform"
    created_at  = timestamp()
  }
}

resource "azurerm_storage_account" "main" {
  # ... other config ...
  tags = merge(
    local.common_tags,
    {
      cost_center = "ai-services"
    }
  )
}
```

**Why this matters:**
- Cost allocation (chargeback)
- Compliance audits
- Automation (find resources by tag)
- Deprecation notices (sunset old components)

### Explicit Dependencies

Use `depends_on` when implicit dependencies are insufficient:

```hcl
# Implicit dependency (Terraform handles automatically)
resource "azurerm_virtual_machine" "app" {
  location              = azurerm_resource_group.main.location
  resource_group_name  = azurerm_resource_group.main.name
  # ← Terraform sees azurerm_resource_group.main and auto-depends
}

# Explicit dependency (when needed)
resource "azurerm_kubernetes_cluster_node_pool" "gpu" {
  kubernetes_cluster_id = azurerm_kubernetes_cluster.main.id
  depends_on = [
    azurerm_role_assignment.acr_pull
    # ← Terraform won't see this dependency, must be explicit
  ]
}
```

## State Management Best Practices

### Remote State with Locking

**Never store state locally.** Use remote backends with locking:

```hcl
# versions.tf
terraform {
  backend "azurerm" {
    resource_group_name  = "rg-smartgen-terraform"
    storage_account_name = "sgterraformstate"
    container_name       = "tfstate"
    key                  = "patronus.tfstate"
    use_oidc              = true  # ← Authenticate without credentials in code
  }
}
```

**Why this matters:**
- Shared state (team can see latest infrastructure)
- Locking prevents concurrent modifications
- Versioning enables rollback
- Encryption at rest and in transit

### State File Organization

Keep separate state for each environment:

```
State files:
  dev.tfstate      ← All dev infrastructure
  staging.tfstate  ← All staging infrastructure
  prod.tfstate     ← All prod infrastructure
```

**Why separate states:**
- Limits blast radius (mistake in dev doesn't affect prod)
- Faster plans (fewer resources to evaluate)
- Clear environment boundaries

**Implementation approach:**
```bash
# Use workspaces (simple)
terraform workspace select dev
terraform apply

# OR use separate backends (recommended for prod)
terraform init -backend-config="bucket=tfstate-dev"
terraform apply
```

### State Security

- ✅ Encrypt state at rest (Azure Storage encryption)
- ✅ Encrypt state in transit (HTTPS)
- ✅ Restrict IAM access (only CI/CD service principal)
- ✅ Enable versioning (rollback capability)
- ✅ NEVER commit .tfstate to Git
- ✅ Use `.gitignore`: `*.tfstate*`

## Pre-Commit Hooks (REQUIRED)

Automate enforcement before code gets committed:

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/antonbabenko/pre-commit-terraform
    rev: v1.85.0
    hooks:
      - id: terraform_fmt
        args: [--recursive, --no-color]
      - id: terraform_validate
        args: [--no-color]
      - id: terraform_docs
        args: [--hook-config=--path-to-file=README.md]
      - id: tflint
        args: [--no-color, --format=compact]
      - id: detect-secrets
        args: [--baseline, .secrets.baseline]
```

**Why this matters:**
- Consistency (all code formatted the same)
- Early validation (catch errors before pushing)
- Documentation stays current (README updated from code)
- Linting catches common mistakes

## Drift Detection

Schedule regular `terraform plan` runs in CI/CD to detect drift:

```bash
# Run nightly in CI/CD
0 2 * * * terraform plan -out=/tmp/drift-check.tfplan

# Alert on ANY differences
if [ -s /tmp/drift-check.tfplan ]; then
  echo "❌ Infrastructure drift detected"
  terraform show /tmp/drift-check.tfplan
  # Send alert to monitoring system
fi
```

**Why this matters:**
- Catch manual infrastructure changes (Portal clicks)
- Identify external modifications
- Keep infrastructure definition in sync with reality

---

# 🏭 SMARTGEN-SPECIFIC GOVERNANCE

These rules apply only to SMARTGEN projects.

## Pre-Write Verification Protocol

**Before writing ANY Terraform code for SMARTGEN:**

### 1. Verify Provider Support (Lessons 5–7)

Check if the provider supports your resource in your region/environment:

```bash
# Example: Azure Container Apps GPU support
az provider show -n Microsoft.App --query "registrationState" -o tsv

# Example: Check regional GPU availability
az container list-supported-images \
  --location <region> \
  --query "[?gpuSku=='T4' || gpuSku=='V100']" -o table

# Check quotas/limits
az quota list \
  --scope /subscriptions/$(az account show -q id -o tsv)/providers/Microsoft.ContainerInstance \
  --output table | grep -i gpu
```

**If using official MCP servers (preferred):**
- Use `@azure`, `@aws`, `@gcp` to query provider capabilities
- More reliable than hand-crafted CLI commands
- Built-in error handling and authentication

### 2. Check Provider Schema

**Every resource has a specific schema** — guessing syntax causes failures.

```bash
# Inspect Terraform schema
terraform providers schema -json | \
  jq '.provider_schemas."registry.terraform.io/hashicorp/azurerm".resource_schemas.<resource_type>'

# Or check official docs
# https://registry.terraform.io/providers/hashicorp/azurerm/latest/docs/resources/<resource_type>
```

**Example mistake:** Assuming `azurerm_container_group` supports nested `gpu {}` block (it doesn't).

### 3. Document Regional Constraints

Add comments linking to provider limitations:

```hcl
# GPU support for Azure Container Instances varies by region
# Supported regions: East US, West Europe, West US 2, Southeast Asia, Central India
# See: https://learn.microsoft.com/en-us/azure/container-instances/container-instances-gpu-configuration
resource "azurerm_container_group" "example" {
  location = "eastus"  # ✅ GPU supported
  # location = "swedencentral"  # ❌ GPU NOT supported in this region
}
```

## Cost and Resource Optimization (Lesson 9)

### GPU Pricing Reference

| Resource | SKU | Cost/Hour | Monthly (Continuous) | Monthly (9am-7pm) | Use Case |
|----------|-----|-----------|----------------------|-------------------|----------|
| Azure Container Instances | CPU only | ~$0.01-0.05 | ~$10-36 | ~$10-36 | Testing, dev |
| Azure Container Instances | V100 GPU | ~$2.50 | ~$1,800 | ~$300-400 | Inference, training |
| Azure Container Apps | T4 GPU | ~$0.60 | ~$432 | ~$70-90 | Inference (cost-effective) |
| Azure Container Apps | A100 GPU | ~$2.50 | ~$1,800 | ~$300-400 | High-performance inference |

### Implementing Time-Based Scheduling

For non-production GPU workloads, schedule auto-start/stop:

```bash
# Azure Automation + Logic Apps approach
# Start container: 9am EET (Finnish time, Europe/Helsinki)
# Stop container: 7pm EET
# Applies Mon-Fri only

# Result: 70-80% cost reduction vs continuous GPU
```

Use Azure Automation runbooks and Logic Apps to schedule resource lifecycle.

### Choosing GPU Tier

- **T4:** Cost-effective (~$0.35/hr on ACI), good for 8B models (Patronus Lynx)
- **V100:** High performance (~$2.50/hr), good for training or very large models
- **A100:** Maximum performance (~$2.50/hr), GPU-intensive ML workloads

For Patronus Lynx 8B inference: **T4 is adequate, more cost-effective than V100.**

---

# ⚠️ Common Mistakes and Fixes

| Mistake | Error | Fix |
|---------|-------|-----|
| Skip validate step | `terraform apply` fails with syntax error | Always: `terraform fmt` → `terraform validate` → `terraform plan` |
| No versions.tf | Provider updates break code silently | Add versions.tf with pinned provider versions (e.g., `~> 3.90`) |
| Variables without descriptions | Documentation generation fails | Add `description` to ALL variables (non-negotiable) |
| Resource names with dashes | Inconsistency across modules | Use underscores: `my_resource` not `my-resource` |
| Plural resource names | Breaks naming conventions | Use singular: `resource "aws_security_group"`, not `aws_security_groups` |
| Missing common_tags | Cost allocation impossible | Define locals.common_tags and apply to ALL resources |
| No state locking | Concurrent applies corrupt state | Use remote backend with locking (Azure Storage, S3+DynamoDB) |
| Store secrets in .tfvars | Secrets committed to Git | Always .gitignore .tfvars, use Azure Key Vault |
| Commit .tfstate | State exposed in Git | Gitignore `*.tfstate*` |
| No pre-commit hooks | Inconsistent formatting, syntax errors | Configure .pre-commit-config.yaml with terraform fmt/validate/tflint |
| Skip plan review | Silent resource deletion | Never skip: plan → REVIEW → apply |
| Use `latest` tag in container images | Old image still runs | Use exact image digest: `image_uri = "repo/image@sha256:abc123"` |
| Deploy GPU to unsupported region | GPU silently not provisioned | Verify regional availability FIRST (SMARTGEN-specific) |

---

# Quick Reference

**Before writing code:**
- [ ] Add versions.tf with pinned provider versions
- [ ] Check provider registration: `az provider show -n <Provider>`
- [ ] Verify regional support (GPU, special SKUs)
- [ ] Review schema: official docs or `terraform providers schema`

**Writing code:**
- [ ] All variables have descriptions
- [ ] Resource names: singular, underscores, no redundancy
- [ ] Include common_tags (locals) on all resources
- [ ] Use explicit depends_on if implicit insufficient
- [ ] Add outputs with `{name}_{type}_{attribute}` pattern

**Before applying:**
```bash
terraform fmt          # Format code
terraform validate     # Check syntax
terraform plan         # Show changes (save to file)
# ⛔ REVIEW PLAN OUTPUT
terraform apply tfplan # Apply approved changes
terraform output       # Show results
```

**Safety rules (NON-NEGOTIABLE):**
- [ ] Never skip `terraform validate`
- [ ] Never use `-var` directly in apply (always use saved tfplan)
- [ ] Never commit `.tfstate` files
- [ ] Never use `latest` tag (use digest)
- [ ] Always verify provider schema before writing resources
- [ ] Always add descriptions to variables
- [ ] Always pin provider versions in versions.tf
- [ ] Always enable state locking
- [ ] Always run drift detection regularly

## When NOT to Use Terraform

- One-time infrastructure: Use Azure Portal or CLI
- Simple resource creation without versioning: Use `az` CLI
- Rapid prototyping: Manual commands, convert to Terraform later
- Secrets management: Use Azure Key Vault, not Terraform

For SMARTGEN: Terraform is used for persistent infrastructure (Container Apps, Storage, Networking). One-off scripts use `az` CLI.
