# 01. AWS 기본 인프라 배포

CloudFormation 기본 스택(`cfn-workshop-base.yaml`)을 배포하여 워크샵에 필요한 네트워크, 스토리지, IAM 리소스를 한 번에 생성합니다.

---

## 사전 확인

- AWS 콘솔에 **AdministratorAccess** 권한으로 로그인되어 있는지 확인합니다.
- 워크샵을 진행할 리전(예: `us-east-1` 또는 `us-west-2`)을 선택합니다.

{% hint style="info" %}
이 워크샵의 EC2 GPU AMI는 **us-east-1**(버지니아)과 **us-west-2**(오레곤)에서 사용할 수 있습니다. 두 리전 중 하나를 선택하세요.
{% endhint %}

---

## CloudFormation 스택 생성

### 1단계: CloudFormation 콘솔 이동

1. [AWS Management Console](https://console.aws.amazon.com/)에 로그인합니다.
2. 상단 검색 바에서 **CloudFormation**을 검색하고 선택합니다.
3. 좌측 메뉴에서 **스택(Stacks)** 을 클릭합니다.

### 2단계: 스택 생성

1. **스택 생성(Create stack)** 버튼을 클릭합니다.
2. **새 리소스 사용(With new resources - standard)** 을 선택합니다.

### 3단계: 템플릿 업로드

1. **템플릿 준비(Prepare template)** 에서 **템플릿 파일 업로드(Upload a template file)** 를 선택합니다.
2. **파일 선택(Choose file)** 을 클릭하고 아래 파일을 업로드합니다:

```
infra/cfn-workshop-base.yaml
```

3. **다음(Next)** 을 클릭합니다.

### 4단계: 파라미터 입력

| 파라미터 | 설명 | 권장값 |
|----------|------|--------|
| **Stack name** | 스택 이름 | `pai-workshop-base` |
| **ProjectName** | 프로젝트 이름 (리소스 태깅에 사용) | `pai-workshop` (기본값) |
| **AllowedCidr** | SSH/DCV 접근 허용 CIDR | 자신의 IP 주소 (예: `203.0.113.50/32`) |

{% hint style="warning" %}
**AllowedCidr** 에 `0.0.0.0/0`을 입력하면 모든 IP에서 접근이 가능합니다. **보안을 위해 반드시 자신의 공인 IP를 입력하세요.** 자신의 IP는 [whatismyip.com](https://www.whatismyip.com/)에서 확인할 수 있으며, `/32`를 붙여 단일 IP로 제한합니다.
{% endhint %}

### 5단계: 옵션 및 생성

1. **스택 옵션 구성(Configure stack options)** 페이지에서 기본값을 유지하고 **다음(Next)** 을 클릭합니다.
2. **검토(Review)** 페이지 하단에서 **"AWS CloudFormation이 IAM 리소스를 생성할 수 있음을 승인합니다"** 체크박스를 선택합니다.
3. **전송(Submit)** 을 클릭합니다.

### 6단계: 배포 완료 대기

- 스택 상태가 **CREATE_IN_PROGRESS** 에서 **CREATE_COMPLETE** 로 변경될 때까지 기다립니다.
- 약 **3-5분** 소요됩니다.
- 상태가 변경되지 않으면 새로고침 버튼을 클릭하세요.

---

## Outputs 값 확인

스택 생성이 완료되면 **출력(Outputs)** 탭을 클릭하여 아래 값들을 메모합니다. 이후 단계에서 사용됩니다.

| 출력 키 | 설명 | 예시 값 |
|---------|------|---------|
| `VpcId` | 생성된 VPC ID | `vpc-0abc1234def56789` |
| `PublicSubnet1Id` | 퍼블릭 서브넷 1 ID | `subnet-0abc1234...` |
| `PublicSubnet2Id` | 퍼블릭 서브넷 2 ID | `subnet-0def5678...` |
| `SecurityGroupId` | 보안 그룹 ID | `sg-0abc1234...` |
| `S3BucketName` | 워크샵용 S3 버킷 이름 | `pai-workshop-bucket-123456` |
| `IAMRoleArn` | 워크샵 IAM 역할 ARN | `arn:aws:iam::123456:role/...` |
| `InstanceProfileArn` | EC2 인스턴스 프로파일 ARN | `arn:aws:iam::123456:instance-profile/...` |

{% hint style="warning" %}
**비용 주의**: 이 스택 자체는 VPC, S3, IAM 리소스만 생성하므로 비용이 거의 발생하지 않습니다. 그러나 이후 단계에서 생성하는 **EC2 GPU 인스턴스(g5.2xlarge)** 와 **SageMaker 도메인**은 시간당 비용이 발생합니다. 워크샵 종료 후 반드시 [정리(Cleanup)](../cleanup/) 단계를 수행하여 불필요한 비용을 방지하세요.
{% endhint %}

---

## 다음 단계

기본 인프라가 준비되었습니다. [02. EC2 GPU 인스턴스 배포](02-ec2-gpu.md)로 진행하세요.
