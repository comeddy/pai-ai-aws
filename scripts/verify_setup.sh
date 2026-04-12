#!/usr/bin/env bash
set -uo pipefail

###############################################################################
# verify_setup.sh - Environment verification for PAI Workshop EC2 GPU instance
###############################################################################

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

PASSED=0
FAILED=0
TOTAL=0

print_banner() {
    echo -e "${CYAN}${BOLD}"
    echo "============================================================"
    echo "  PAI Workshop - Environment Verification"
    echo "============================================================"
    echo -e "${NC}"
}

check_pass() {
    local label="$1"
    local detail="${2:-}"
    PASSED=$((PASSED + 1))
    TOTAL=$((TOTAL + 1))
    echo -e "  [${GREEN}PASS${NC}] ${label}"
    if [[ -n "$detail" ]]; then
        echo -e "         ${detail}"
    fi
}

check_fail() {
    local label="$1"
    local detail="${2:-}"
    FAILED=$((FAILED + 1))
    TOTAL=$((TOTAL + 1))
    echo -e "  [${RED}FAIL${NC}] ${label}"
    if [[ -n "$detail" ]]; then
        echo -e "         ${detail}"
    fi
}

# ---------- GPU ----------
check_gpu() {
    echo -e "\n${BOLD}GPU${NC}"
    if command -v nvidia-smi &>/dev/null; then
        local gpu_info
        gpu_info=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)
        if [[ $? -eq 0 && -n "$gpu_info" ]]; then
            check_pass "nvidia-smi" "$gpu_info"
        else
            check_fail "nvidia-smi" "Command exists but failed to query GPU"
        fi
    else
        check_fail "nvidia-smi" "nvidia-smi not found"
    fi
}

# ---------- Docker ----------
check_docker() {
    echo -e "\n${BOLD}Docker${NC}"
    if command -v docker &>/dev/null; then
        local docker_ver
        docker_ver=$(docker --version 2>/dev/null)
        if [[ $? -eq 0 ]]; then
            check_pass "Docker installed" "$docker_ver"
        else
            check_fail "Docker installed" "docker --version failed"
        fi
    else
        check_fail "Docker installed" "docker not found"
    fi

    if docker info 2>/dev/null | grep -qi nvidia; then
        check_pass "NVIDIA Docker runtime" "NVIDIA runtime detected"
    else
        check_fail "NVIDIA Docker runtime" "NVIDIA runtime not found in docker info"
    fi
}

# ---------- NGC CLI ----------
check_ngc() {
    echo -e "\n${BOLD}NGC CLI${NC}"
    if command -v ngc &>/dev/null; then
        local ngc_ver
        ngc_ver=$(ngc --version 2>/dev/null)
        if [[ $? -eq 0 ]]; then
            check_pass "NGC CLI" "$ngc_ver"
        else
            check_fail "NGC CLI" "ngc --version failed"
        fi
    else
        check_fail "NGC CLI" "ngc not found"
    fi
}

# ---------- Isaac Sim Container ----------
check_isaac_sim() {
    echo -e "\n${BOLD}Isaac Sim Container${NC}"
    if docker images 2>/dev/null | grep -q isaac-sim; then
        local image_info
        image_info=$(docker images --format "{{.Repository}}:{{.Tag}} ({{.Size}})" 2>/dev/null | grep isaac-sim | head -1)
        check_pass "Isaac Sim image" "$image_info"
    else
        check_fail "Isaac Sim image" "No isaac-sim image found"
    fi
}

# ---------- Python ----------
check_python() {
    echo -e "\n${BOLD}Python${NC}"
    if command -v python3 &>/dev/null; then
        local py_ver
        py_ver=$(python3 --version 2>/dev/null)
        if [[ $? -eq 0 ]]; then
            # Check version >= 3.10
            local minor
            minor=$(python3 -c "import sys; print(sys.version_info.minor)" 2>/dev/null)
            local major
            major=$(python3 -c "import sys; print(sys.version_info.major)" 2>/dev/null)
            if [[ "$major" -eq 3 && "$minor" -ge 10 ]]; then
                check_pass "Python 3.10+" "$py_ver"
            else
                check_fail "Python 3.10+" "$py_ver (need 3.10+)"
            fi
        else
            check_fail "Python 3.10+" "python3 --version failed"
        fi
    else
        check_fail "Python 3.10+" "python3 not found"
    fi
}

# ---------- AWS CLI ----------
check_aws_cli() {
    echo -e "\n${BOLD}AWS CLI${NC}"
    if command -v aws &>/dev/null; then
        local aws_ver
        aws_ver=$(aws --version 2>/dev/null)
        if [[ $? -eq 0 ]]; then
            check_pass "AWS CLI" "$aws_ver"
        else
            check_fail "AWS CLI" "aws --version failed"
        fi
    else
        check_fail "AWS CLI" "aws not found"
    fi
}

# ---------- AWS Identity ----------
check_aws_identity() {
    echo -e "\n${BOLD}AWS Identity${NC}"
    local identity
    identity=$(aws sts get-caller-identity --output text 2>/dev/null)
    if [[ $? -eq 0 && -n "$identity" ]]; then
        local account arn
        account=$(aws sts get-caller-identity --query Account --output text 2>/dev/null)
        arn=$(aws sts get-caller-identity --query Arn --output text 2>/dev/null)
        check_pass "AWS Identity" "Account: ${account}, ARN: ${arn}"
    else
        check_fail "AWS Identity" "aws sts get-caller-identity failed"
    fi
}

# ---------- S3 Access ----------
check_s3_access() {
    echo -e "\n${BOLD}S3 Access${NC}"
    local bucket="${PAI_S3_BUCKET:-${1:-}}"
    if [[ -z "$bucket" ]]; then
        check_fail "S3 bucket access" "PAI_S3_BUCKET not set and no bucket parameter provided"
        return
    fi
    if aws s3 ls "s3://${bucket}" &>/dev/null; then
        check_pass "S3 bucket access" "s3://${bucket}"
    else
        check_fail "S3 bucket access" "Cannot access s3://${bucket}"
    fi
}

# ---------- Main ----------
main() {
    print_banner

    check_gpu
    check_docker
    check_ngc
    check_isaac_sim
    check_python
    check_aws_cli
    check_aws_identity
    check_s3_access "${1:-}"

    echo ""
    echo -e "${BOLD}============================================================${NC}"
    if [[ $FAILED -eq 0 ]]; then
        echo -e "  ${GREEN}${BOLD}All checks passed: ${PASSED}/${TOTAL}${NC}"
    else
        echo -e "  ${YELLOW}${BOLD}Results: ${PASSED}/${TOTAL} checks passed, ${FAILED} failed${NC}"
    fi
    echo -e "${BOLD}============================================================${NC}"
    echo ""

    if [[ $FAILED -gt 0 ]]; then
        exit 1
    fi
}

main "$@"
