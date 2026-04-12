#!/usr/bin/env bash
set -uo pipefail

###############################################################################
# cleanup.sh - Resource cleanup for PAI Workshop
###############################################################################

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

PREFIX="${1:-pai-workshop}"
FAILURES=()

log_info()  { echo -e "  ${CYAN}[INFO]${NC}  $*"; }
log_ok()    { echo -e "  ${GREEN}[OK]${NC}    $*"; }
log_warn()  { echo -e "  ${YELLOW}[WARN]${NC}  $*"; }
log_fail()  { echo -e "  ${RED}[FAIL]${NC}  $*"; FAILURES+=("$*"); }

print_banner() {
    echo -e "${RED}${BOLD}"
    echo "============================================================"
    echo "  WARNING: PAI Workshop Resource Cleanup"
    echo "============================================================"
    echo -e "${NC}"
    echo -e "  ${YELLOW}This will delete all workshop resources!${NC}"
    echo -e "  Stack prefix: ${BOLD}${PREFIX}${NC}"
    echo ""
}

confirm() {
    read -rp "  Are you sure you want to proceed? (y/N): " answer
    if [[ "${answer,,}" != "y" ]]; then
        echo -e "\n  Aborted."
        exit 0
    fi
    echo ""
}

# ---------- EC2 Instances ----------
cleanup_ec2() {
    echo -e "${BOLD}[1/5] Terminating EC2 instances (Project=pai-workshop)${NC}"

    local instance_ids
    instance_ids=$(aws ec2 describe-instances \
        --filters "Name=tag:Project,Values=pai-workshop" \
                  "Name=instance-state-name,Values=pending,running,stopping,stopped" \
        --query "Reservations[].Instances[].InstanceId" \
        --output text 2>/dev/null)

    if [[ -z "$instance_ids" || "$instance_ids" == "None" ]]; then
        log_info "No running EC2 instances found"
        return
    fi

    for iid in $instance_ids; do
        log_info "Terminating instance: ${iid}"
        if aws ec2 terminate-instances --instance-ids "$iid" &>/dev/null; then
            log_ok "Terminated ${iid}"
        else
            log_fail "Failed to terminate ${iid}"
        fi
    done

    log_info "Waiting for instances to terminate..."
    # shellcheck disable=SC2086
    aws ec2 wait instance-terminated --instance-ids $instance_ids 2>/dev/null || true
    log_ok "EC2 cleanup complete"
}

# ---------- S3 Bucket ----------
cleanup_s3() {
    echo -e "\n${BOLD}[2/5] Emptying S3 bucket${NC}"

    local bucket="${PAI_S3_BUCKET:-}"
    if [[ -z "$bucket" ]]; then
        # Try to find bucket by prefix
        bucket=$(aws s3api list-buckets --query "Buckets[?starts_with(Name, '${PREFIX}')].Name" --output text 2>/dev/null | head -1)
    fi

    if [[ -z "$bucket" || "$bucket" == "None" ]]; then
        log_info "No S3 bucket found"
        return
    fi

    read -rp "  Empty and prepare bucket s3://${bucket} for deletion? (y/N): " s3_answer
    if [[ "${s3_answer,,}" != "y" ]]; then
        log_warn "Skipped S3 bucket cleanup"
        return
    fi

    log_info "Emptying bucket: s3://${bucket}"
    if aws s3 rm "s3://${bucket}" --recursive &>/dev/null; then
        log_ok "Bucket emptied: ${bucket}"
    else
        log_fail "Failed to empty bucket: ${bucket}"
    fi

    # Also remove versioned objects if versioning is enabled
    local versions
    versions=$(aws s3api list-object-versions --bucket "$bucket" \
        --query "Versions[].{Key:Key,VersionId:VersionId}" --output json 2>/dev/null)
    if [[ -n "$versions" && "$versions" != "null" && "$versions" != "[]" ]]; then
        log_info "Removing versioned objects..."
        aws s3api list-object-versions --bucket "$bucket" \
            --query '{Objects: Versions[].{Key:Key,VersionId:VersionId}}' --output json 2>/dev/null | \
            aws s3api delete-objects --bucket "$bucket" --delete file:///dev/stdin &>/dev/null || true
    fi

    local markers
    markers=$(aws s3api list-object-versions --bucket "$bucket" \
        --query "DeleteMarkers[].{Key:Key,VersionId:VersionId}" --output json 2>/dev/null)
    if [[ -n "$markers" && "$markers" != "null" && "$markers" != "[]" ]]; then
        log_info "Removing delete markers..."
        aws s3api list-object-versions --bucket "$bucket" \
            --query '{Objects: DeleteMarkers[].{Key:Key,VersionId:VersionId}}' --output json 2>/dev/null | \
            aws s3api delete-objects --bucket "$bucket" --delete file:///dev/stdin &>/dev/null || true
    fi
}

# ---------- CloudFormation Stacks ----------
cleanup_cfn() {
    echo -e "\n${BOLD}[3/5] Deleting CloudFormation stacks${NC}"

    local stacks=("${PREFIX}-sagemaker" "${PREFIX}-ec2-gpu" "${PREFIX}-base")

    for stack in "${stacks[@]}"; do
        if aws cloudformation describe-stacks --stack-name "$stack" &>/dev/null; then
            log_info "Deleting stack: ${stack}"
            if aws cloudformation delete-stack --stack-name "$stack" 2>/dev/null; then
                log_info "Waiting for stack deletion: ${stack}"
                if aws cloudformation wait stack-delete-complete --stack-name "$stack" 2>/dev/null; then
                    log_ok "Deleted stack: ${stack}"
                else
                    log_fail "Stack deletion may have failed: ${stack}"
                fi
            else
                log_fail "Failed to initiate deletion of stack: ${stack}"
            fi
        else
            log_info "Stack not found (already deleted?): ${stack}"
        fi
    done
}

# ---------- ECR Repositories ----------
cleanup_ecr() {
    echo -e "\n${BOLD}[4/5] Deleting ECR repositories (prefix: ${PREFIX})${NC}"

    local repos
    repos=$(aws ecr describe-repositories \
        --query "repositories[?starts_with(repositoryName, '${PREFIX}')].repositoryName" \
        --output text 2>/dev/null)

    if [[ -z "$repos" || "$repos" == "None" ]]; then
        log_info "No ECR repositories found with prefix: ${PREFIX}"
        return
    fi

    for repo in $repos; do
        log_info "Deleting ECR repository: ${repo}"
        if aws ecr delete-repository --repository-name "$repo" --force &>/dev/null; then
            log_ok "Deleted ECR repository: ${repo}"
        else
            log_fail "Failed to delete ECR repository: ${repo}"
        fi
    done
}

# ---------- IoT Greengrass ----------
cleanup_greengrass() {
    echo -e "\n${BOLD}[5/5] Cleaning up IoT Greengrass resources${NC}"

    # Delete Greengrass core devices by prefix
    local core_devices
    core_devices=$(aws greengrassv2 list-core-devices \
        --query "coreDevices[?starts_with(coreDeviceThingName, '${PREFIX}')].coreDeviceThingName" \
        --output text 2>/dev/null)

    if [[ -z "$core_devices" || "$core_devices" == "None" ]]; then
        log_info "No Greengrass core devices found with prefix: ${PREFIX}"
    else
        for device in $core_devices; do
            log_info "Deleting Greengrass core device: ${device}"
            if aws greengrassv2 delete-core-device --core-device-thing-name "$device" &>/dev/null; then
                log_ok "Deleted core device: ${device}"
            else
                log_fail "Failed to delete core device: ${device}"
            fi
        done
    fi

    # Delete IoT things by prefix
    local things
    things=$(aws iot list-things \
        --query "things[?starts_with(thingName, '${PREFIX}')].thingName" \
        --output text 2>/dev/null)

    if [[ -z "$things" || "$things" == "None" ]]; then
        log_info "No IoT things found with prefix: ${PREFIX}"
    else
        for thing in $things; do
            # Detach principals before deleting
            local principals
            principals=$(aws iot list-thing-principals --thing-name "$thing" \
                --query "principals" --output text 2>/dev/null)
            if [[ -n "$principals" && "$principals" != "None" ]]; then
                for principal in $principals; do
                    aws iot detach-thing-principal --thing-name "$thing" --principal "$principal" &>/dev/null || true
                done
            fi

            log_info "Deleting IoT thing: ${thing}"
            if aws iot delete-thing --thing-name "$thing" &>/dev/null; then
                log_ok "Deleted IoT thing: ${thing}"
            else
                log_fail "Failed to delete IoT thing: ${thing}"
            fi
        done
    fi

    # Delete Greengrass deployments by prefix
    local deployments
    deployments=$(aws greengrassv2 list-deployments \
        --query "deployments[?starts_with(deploymentName, '${PREFIX}')].deploymentId" \
        --output text 2>/dev/null)

    if [[ -z "$deployments" || "$deployments" == "None" ]]; then
        log_info "No Greengrass deployments found with prefix: ${PREFIX}"
    else
        for dep_id in $deployments; do
            log_info "Cancelling Greengrass deployment: ${dep_id}"
            aws greengrassv2 cancel-deployment --deployment-id "$dep_id" &>/dev/null || true
            if aws greengrassv2 delete-deployment --deployment-id "$dep_id" &>/dev/null; then
                log_ok "Deleted deployment: ${dep_id}"
            else
                log_fail "Failed to delete deployment: ${dep_id}"
            fi
        done
    fi
}

# ---------- Main ----------
main() {
    print_banner
    confirm

    cleanup_ec2
    cleanup_s3
    cleanup_cfn
    cleanup_ecr
    cleanup_greengrass

    echo ""
    echo -e "${BOLD}============================================================${NC}"
    if [[ ${#FAILURES[@]} -eq 0 ]]; then
        echo -e "  ${GREEN}${BOLD}Cleanup complete. All resources deleted successfully.${NC}"
    else
        echo -e "  ${YELLOW}${BOLD}Cleanup complete with ${#FAILURES[@]} failure(s):${NC}"
        for f in "${FAILURES[@]}"; do
            echo -e "    ${RED}- ${f}${NC}"
        done
    fi
    echo -e "${BOLD}============================================================${NC}"
    echo ""

    if [[ ${#FAILURES[@]} -gt 0 ]]; then
        exit 1
    fi
}

main "$@"
