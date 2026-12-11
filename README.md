# Artificial Intelligence and Control for Autonomous Driving

> **팀 프로젝트 · NORA**  
> 제주 노형동 도로를 SUMO에서 재현하고, 교차로·차선 변경·합류 등 상황에서 자율주행 정책을 학습하고 평가했습니다. 이 저장소는 수업 자료를 담은 개인 포크입니다. 팀 구현, 실행 방법, 공개 데이터는 아래에서 확인할 수 있습니다.

| 자료 | 내용 |
| --- | --- |
| [프로젝트 페이지](https://tom020723.github.io/nora-project/) | 시뮬레이션 영상과 모델 비교 |
| [팀 코드](https://github.com/tom020723/Artificial-Intelligence-and-Control-for-Autonomous-Driving) · [재현 가이드](https://github.com/tom020723/Artificial-Intelligence-and-Control-for-Autonomous-Driving/blob/main/docs/REPRODUCE.md) | 훈련·평가·데이터 수집 |
| [Nohyeong-AV](https://huggingface.co/datasets/skku-av-team7/Nohyeong-AV) · [데이터 명세](https://github.com/tom020723/Artificial-Intelligence-and-Control-for-Autonomous-Driving/blob/main/docs/data_columns_submission.md) | 10,000,262개 주행 전이, 62,457개 에피소드 |

**내가 맡은 일** · 신호색·정지선 거리·목표 차로의 주변 차량·행동 전후 상태·충돌 여부 등 주행 판단을 재구성할 수 있는 컬럼을 설계했습니다. 시뮬레이션에서 데이터를 수집해 Hugging Face에 공개하고, 교통량을 분배하기 위한 신호 시간 조정에 참여했습니다.

---

> **자율주행 인공지능 및 제어 — Course Project Materials**

수업 프로젝트에 필요한 자료를 순서대로 정리합니다.

---

## 📚 Project Materials

### 개인별 진행

### 0. Project Introduction

- [프로젝트 소개 및 전체 진행 방향](./project_materials/0_Project_Introduction.md)

### 1. SUMO Installation

- [Windows — SUMO 설치 및 환경 설정](./project_materials/1_SUMO_Windows_Setup.md)
- [macOS (Apple Silicon) — SUMO 설치 및 환경 설정](./project_materials/1_SUMO_macOS_AppleSilicon_Setup.md)

### 2. Road Environment Construction

- [도로 및 모델 POMDP 구조 이해](./project_materials/2_Road_Environment_Construction.md)

---

### 팀별 진행 (1-2명으로 구성, 자율 building)

### 3. Model Training — Behavior Cloning

- [모방학습 기반 자율주행 의사결정 모델 학습](./project_materials/3_Model_Training_BC.md)

### 팀별 진행 (자율 building)

### 4. Model Training — Reinforcement Learning

- [강화학습 기반 자율주행 의사결정 모델 학습](./project_materials/4_Model_Training_RL.md)

---
### 팀별 진행 (3-5명으로 구성, 자율 building)

### 5. Project Preparation

- [프로젝트 진행을 위한 코드 소개](./project_materials/5_Project_Preparation.md)

### 이후. 팀별 프로젝트 진행

#### 평가 기준

- [프로젝트 평가 기준 소개](./project_materials/6_Project_Evaluation.md)
- [동료 평가 표](https://docs.google.com/document/d/1czmE5ofrKckau2rMwK4-wXax-f5QrUia/edit?usp=sharing&ouid=107893289049883287038&rtpof=true&sd=true)

#### 프로젝트 컨설팅

- [팀별 컨설팅 진행 소개](./project_materials/7_Project_Consulting.md)
---
> 수업 자료는 `project_materials/` 폴더에서도 확인 가능합니다.
