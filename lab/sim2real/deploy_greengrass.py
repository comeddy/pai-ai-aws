"""Deploy Isaac ROS navigation stack via AWS IoT Greengrass.

Handles: core device registration, component version creation,
deployment, monitoring, and OTA model updates.

Usage:
    python lab/sim2real/deploy_greengrass.py --action deploy --thing-name pai-robot-001
    python lab/sim2real/deploy_greengrass.py --action update-model --model-version 1.1.0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
COMPONENT_NAME = "com.workshop.isaac-ros-navigation"
RECIPE_PATH = Path(__file__).parent / "greengrass_component.json"
S3_BUCKET = "pai-workshop"
S3_COMPONENT_PREFIX = "components"
S3_MODEL_PREFIX = "models/tensorrt"
IOT_POLICY_NAME = "PaiGreengrassCorePolicy"

IOT_POLICY_DOCUMENT = json.dumps(
    {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "iot:Connect",
                    "iot:Publish",
                    "iot:Subscribe",
                    "iot:Receive",
                    "greengrass:*",
                ],
                "Resource": "*",
            }
        ],
    }
)


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------


def _clients(region: str):
    """Return a tuple of (iot, greengrassv2, s3) boto3 clients."""
    iot = boto3.client("iot", region_name=region)
    ggv2 = boto3.client("greengrassv2", region_name=region)
    s3 = boto3.client("s3", region_name=region)
    return iot, ggv2, s3


# ---------------------------------------------------------------------------
# 1. Register Core Device
# ---------------------------------------------------------------------------


def register_core_device(
    thing_name: str,
    thing_group: str,
    region: str,
) -> Dict[str, Any]:
    """Create an IoT Thing, certificate, policy, and register as Greengrass core.

    Returns:
        Dict with ``thing_arn``, ``certificate_arn``, ``certificate_pem``,
        ``private_key``, ``core_device_status``.
    """
    iot, ggv2, _ = _clients(region)
    result: Dict[str, Any] = {}

    # -- Create IoT Thing ------------------------------------------------------
    logger.info("Creating IoT Thing: %s", thing_name)
    try:
        thing_resp = iot.create_thing(thingName=thing_name)
        result["thing_arn"] = thing_resp["thingArn"]
    except ClientError as e:
        if e.response["Error"]["Code"] == "ResourceAlreadyExistsException":
            logger.info("Thing %s already exists", thing_name)
            thing_resp = iot.describe_thing(thingName=thing_name)
            result["thing_arn"] = thing_resp["thingArn"]
        else:
            raise

    # -- Create Thing Group (if specified) -------------------------------------
    if thing_group:
        logger.info("Ensuring thing group: %s", thing_group)
        try:
            group_resp = iot.create_thing_group(thingGroupName=thing_group)
            result["thing_group_arn"] = group_resp["thingGroupArn"]
        except ClientError as e:
            if e.response["Error"]["Code"] == "ResourceAlreadyExistsException":
                group_resp = iot.describe_thing_group(thingGroupName=thing_group)
                result["thing_group_arn"] = group_resp["thingGroupArn"]
            else:
                raise

        iot.add_thing_to_thing_group(
            thingGroupName=thing_group, thingName=thing_name
        )

    # -- Create certificate + keys --------------------------------------------
    logger.info("Creating certificate and keys ...")
    cert_resp = iot.create_keys_and_certificate(setAsActive=True)
    result["certificate_arn"] = cert_resp["certificateArn"]
    result["certificate_id"] = cert_resp["certificateId"]
    result["certificate_pem"] = cert_resp["certificatePem"]
    result["private_key"] = cert_resp["keyPair"]["PrivateKey"]

    # Save locally
    certs_dir = Path("output/certs") / thing_name
    certs_dir.mkdir(parents=True, exist_ok=True)
    (certs_dir / "device.pem.crt").write_text(result["certificate_pem"])
    (certs_dir / "private.pem.key").write_text(result["private_key"])
    logger.info("Certificates saved to %s", certs_dir)

    # -- Ensure IoT policy exists ----------------------------------------------
    logger.info("Ensuring IoT policy: %s", IOT_POLICY_NAME)
    try:
        iot.create_policy(
            policyName=IOT_POLICY_NAME,
            policyDocument=IOT_POLICY_DOCUMENT,
        )
    except ClientError as e:
        if e.response["Error"]["Code"] != "ResourceAlreadyExistsException":
            raise

    # Attach policy + thing to certificate
    iot.attach_policy(policyName=IOT_POLICY_NAME, target=cert_resp["certificateArn"])
    iot.attach_thing_principal(
        thingName=thing_name, principal=cert_resp["certificateArn"]
    )

    # -- Associate Greengrass service role (idempotent) ------------------------
    try:
        ggv2.get_service_role_for_account()
    except Exception:
        logger.warning(
            "No Greengrass service role associated. "
            "Ensure the Greengrass service role is configured in your account."
        )

    logger.info("Core device %s registered successfully", thing_name)
    return result


# ---------------------------------------------------------------------------
# 2. Create Component Version
# ---------------------------------------------------------------------------


def create_component_version(
    region: str,
    component_version: Optional[str] = None,
    model_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Upload the Greengrass component recipe and create a new version.

    Returns:
        Dict with ``component_name``, ``component_version``, ``arn``.
    """
    _, ggv2, s3_client = _clients(region)

    # Load and optionally patch recipe
    recipe = json.loads(RECIPE_PATH.read_text())

    if component_version:
        recipe["ComponentVersion"] = component_version
    if model_version:
        recipe["ComponentConfiguration"]["DefaultConfiguration"][
            "ModelVersion"
        ] = model_version
        recipe["ComponentConfiguration"]["DefaultConfiguration"][
            "S3ModelPath"
        ] = f"s3://{S3_BUCKET}/{S3_MODEL_PREFIX}/v{model_version}/"

    recipe_json = json.dumps(recipe)

    logger.info(
        "Creating component version: %s v%s",
        recipe["ComponentName"],
        recipe["ComponentVersion"],
    )

    resp = ggv2.create_component_version(inlineRecipe=recipe_json.encode("utf-8"))

    result = {
        "component_name": resp.get("componentName", recipe["ComponentName"]),
        "component_version": resp.get(
            "componentVersion", recipe["ComponentVersion"]
        ),
        "arn": resp["arn"],
        "status": resp.get("status", {}).get("componentState", "UNKNOWN"),
    }
    logger.info("Component created: %s", result["arn"])
    return result


# ---------------------------------------------------------------------------
# 3. Create Deployment
# ---------------------------------------------------------------------------


def create_deployment(
    thing_name: str,
    thing_group: str,
    region: str,
    component_version: str = "1.0.0",
    config_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deploy the Isaac ROS component to a target core device or thing group.

    Returns:
        Dict with ``deployment_id``, ``iot_job_id``.
    """
    iot, ggv2, _ = _clients(region)

    # Resolve target ARN (prefer group, fallback to single thing)
    if thing_group:
        try:
            group_resp = iot.describe_thing_group(thingGroupName=thing_group)
            target_arn = group_resp["thingGroupArn"]
        except ClientError:
            logger.warning(
                "Thing group %s not found – deploying to single device", thing_group
            )
            thing_resp = iot.describe_thing(thingName=thing_name)
            target_arn = thing_resp["thingArn"]
    else:
        thing_resp = iot.describe_thing(thingName=thing_name)
        target_arn = thing_resp["thingArn"]

    # Build component config
    component_config: Dict[str, Any] = {
        COMPONENT_NAME: {
            "componentVersion": component_version,
        }
    }
    if config_overrides:
        component_config[COMPONENT_NAME]["configurationUpdate"] = {
            "merge": json.dumps(config_overrides)
        }

    logger.info("Creating deployment to %s", target_arn)
    resp = ggv2.create_deployment(
        targetArn=target_arn,
        deploymentName=f"isaac-ros-nav-{thing_name}-{int(time.time())}",
        components=component_config,
        deploymentPolicies={
            "failureHandlingPolicy": "ROLLBACK",
            "componentUpdatePolicy": {
                "timeoutInSeconds": 300,
                "action": "NOTIFY_COMPONENTS",
            },
            "configurationValidationPolicy": {"timeoutInSeconds": 60},
        },
    )

    result = {
        "deployment_id": resp["deploymentId"],
        "iot_job_id": resp.get("iotJobId", ""),
        "target_arn": target_arn,
    }
    logger.info("Deployment created: %s", result["deployment_id"])
    return result


# ---------------------------------------------------------------------------
# 4. Monitor Deployment
# ---------------------------------------------------------------------------


def monitor_deployment(
    deployment_id: str,
    region: str,
    timeout_seconds: int = 600,
    poll_interval: int = 15,
) -> Dict[str, Any]:
    """Poll deployment status until COMPLETED or FAILED.

    Returns:
        Dict with ``deployment_id``, ``status``, ``duration_seconds``.
    """
    _, ggv2, _ = _clients(region)

    terminal_states = {"COMPLETED", "FAILED", "CANCELED"}
    start = time.time()

    logger.info("Monitoring deployment %s (timeout %ds) ...", deployment_id, timeout_seconds)

    while True:
        elapsed = time.time() - start
        if elapsed > timeout_seconds:
            logger.error("Deployment monitoring timed out after %ds", timeout_seconds)
            return {
                "deployment_id": deployment_id,
                "status": "TIMEOUT",
                "duration_seconds": round(elapsed, 1),
            }

        resp = ggv2.get_deployment(deploymentId=deployment_id)
        status = resp.get("deploymentStatus", "UNKNOWN")
        logger.info(
            "  [%3.0fs] Status: %s", elapsed, status
        )

        if status in terminal_states:
            result = {
                "deployment_id": deployment_id,
                "status": status,
                "duration_seconds": round(elapsed, 1),
            }
            if status == "COMPLETED":
                logger.info("Deployment COMPLETED in %.0fs", elapsed)
            else:
                logger.error("Deployment %s after %.0fs", status, elapsed)
                # Fetch failure reason if available
                reason = resp.get("statusReason", "")
                if reason:
                    result["reason"] = reason
                    logger.error("Reason: %s", reason)
            return result

        time.sleep(poll_interval)


# ---------------------------------------------------------------------------
# 5. OTA Model Update
# ---------------------------------------------------------------------------


def update_model(
    thing_name: str,
    thing_group: str,
    model_version: str,
    region: str,
) -> Dict[str, Any]:
    """Perform an OTA model update by bumping S3ModelPath and redeploying.

    Returns:
        Dict with ``component``, ``deployment`` results.
    """
    logger.info("OTA model update to version %s", model_version)

    # Bump patch version on the component
    component_version = f"1.0.{model_version.replace('.', '')}"

    comp_result = create_component_version(
        region=region,
        component_version=component_version,
        model_version=model_version,
    )

    deploy_result = create_deployment(
        thing_name=thing_name,
        thing_group=thing_group,
        region=region,
        component_version=component_version,
        config_overrides={
            "ModelVersion": model_version,
            "S3ModelPath": f"s3://{S3_BUCKET}/{S3_MODEL_PREFIX}/v{model_version}/",
            "DownloadModels": "true",
        },
    )

    monitor_result = monitor_deployment(deploy_result["deployment_id"], region)

    return {
        "component": comp_result,
        "deployment": deploy_result,
        "monitor": monitor_result,
    }


# ---------------------------------------------------------------------------
# 6. Get deployment status
# ---------------------------------------------------------------------------


def get_status(thing_name: str, region: str) -> Dict[str, Any]:
    """Get the current status of a core device and its latest deployment."""
    _, ggv2, _ = _clients(region)

    result: Dict[str, Any] = {"thing_name": thing_name}

    # Core device status
    try:
        core_resp = ggv2.get_core_device(coreDeviceThingName=thing_name)
        result["core_device"] = {
            "status": core_resp.get("status", "UNKNOWN"),
            "last_status_update": str(
                core_resp.get("lastStatusUpdateTimestamp", "")
            ),
            "platform": core_resp.get("platform", ""),
        }
    except ClientError as e:
        result["core_device"] = {"error": str(e)}

    # List installed components
    try:
        comp_resp = ggv2.list_installed_components(
            coreDeviceThingName=thing_name, maxResults=10
        )
        result["installed_components"] = [
            {
                "name": c["componentName"],
                "version": c["componentVersion"],
                "lifecycle_state": c.get("lifecycleState", "UNKNOWN"),
            }
            for c in comp_resp.get("installedComponents", [])
        ]
    except ClientError as e:
        result["installed_components"] = {"error": str(e)}

    return result


# ---------------------------------------------------------------------------
# 7. Cleanup
# ---------------------------------------------------------------------------


def cleanup(thing_name: str, thing_group: str, region: str) -> None:
    """Remove IoT thing, certificates, and Greengrass resources."""
    iot, ggv2, _ = _clients(region)

    logger.info("Cleaning up resources for %s ...", thing_name)

    # Detach and delete certificates
    try:
        principals = iot.list_thing_principals(thingName=thing_name)
        for principal_arn in principals.get("principals", []):
            cert_id = principal_arn.split("/")[-1]
            logger.info("Detaching certificate %s", cert_id)

            # Detach policies
            policies = iot.list_attached_policies(target=principal_arn)
            for pol in policies.get("policies", []):
                iot.detach_policy(policyName=pol["policyName"], target=principal_arn)

            iot.detach_thing_principal(thingName=thing_name, principal=principal_arn)
            iot.update_certificate(
                certificateId=cert_id, newStatus="INACTIVE"
            )
            iot.delete_certificate(certificateId=cert_id, forceDelete=True)
    except ClientError:
        logger.exception("Error cleaning up certificates")

    # Remove from thing group
    if thing_group:
        try:
            iot.remove_thing_from_thing_group(
                thingGroupName=thing_group, thingName=thing_name
            )
        except ClientError:
            pass

    # Delete thing
    try:
        iot.delete_thing(thingName=thing_name)
        logger.info("Deleted thing: %s", thing_name)
    except ClientError:
        logger.exception("Error deleting thing")

    # Delete component versions
    try:
        versions = ggv2.list_component_versions(
            arn=f"arn:aws:greengrass:{region}::{COMPONENT_NAME}"
        )
        for v in versions.get("componentVersions", []):
            logger.info("Deleting component %s", v["arn"])
            ggv2.delete_component(arn=v["arn"])
    except ClientError:
        logger.info("No component versions to clean up")

    logger.info("Cleanup complete")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deploy Isaac ROS navigation stack via AWS IoT Greengrass"
    )
    parser.add_argument(
        "--action",
        type=str,
        required=True,
        choices=["register", "deploy", "status", "update-model", "cleanup"],
        help="Action to perform",
    )
    parser.add_argument(
        "--thing-name",
        type=str,
        default="pai-robot-001",
        help="IoT Thing name for the core device (default: pai-robot-001)",
    )
    parser.add_argument(
        "--thing-group",
        type=str,
        default="pai-robots",
        help="IoT Thing Group name (default: pai-robots)",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="1.0.0",
        help="Model version for OTA update (default: 1.0.0)",
    )
    parser.add_argument(
        "--region",
        type=str,
        default=os.environ.get("AWS_DEFAULT_REGION", "us-west-2"),
        help="AWS region (default: us-west-2 or $AWS_DEFAULT_REGION)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    args = parse_args(argv)
    action = args.action

    if action == "register":
        result = register_core_device(
            thing_name=args.thing_name,
            thing_group=args.thing_group,
            region=args.region,
        )
        # Don't print private key to console
        safe = {k: v for k, v in result.items() if k != "private_key"}
        print(json.dumps(safe, indent=2, default=str))

    elif action == "deploy":
        deploy_result = create_deployment(
            thing_name=args.thing_name,
            thing_group=args.thing_group,
            region=args.region,
        )
        print(json.dumps(deploy_result, indent=2, default=str))

        # Auto-monitor
        monitor_result = monitor_deployment(
            deploy_result["deployment_id"], args.region
        )
        print(json.dumps(monitor_result, indent=2, default=str))

    elif action == "status":
        result = get_status(args.thing_name, args.region)
        print(json.dumps(result, indent=2, default=str))

    elif action == "update-model":
        result = update_model(
            thing_name=args.thing_name,
            thing_group=args.thing_group,
            model_version=args.model_version,
            region=args.region,
        )
        print(json.dumps(result, indent=2, default=str))

    elif action == "cleanup":
        cleanup(
            thing_name=args.thing_name,
            thing_group=args.thing_group,
            region=args.region,
        )

    else:
        logger.error("Unknown action: %s", action)
        sys.exit(1)


if __name__ == "__main__":
    main()
