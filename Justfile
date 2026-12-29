# Dry run of the autoconf controller on a Mac with minikube.
#
# Needs Docker Desktop running:
#   > brew install just         # once
#   > just tools                # once
#
# Start the cluster (first time, and again after a reboot):
#   > just start-cluster        # start minikube (first time, and again after a reboot)
#   > just setup-cluster        # install the operators, create the queue
#   > just setup-controller     # install Python packages and build the controller
#
# Start the controller in another terminal:
#   > just controller           # start the controller
#
# -------------------------------------------------------------------------
# FairGPU configuration (if policy is used)
# -------------------------------------------------------------------------
# Start the recommender and the admission servers in another two terminals:
#   > just recommender          # start the recommender server
#   > just admission            # start the admission server
# -------------------------------------------------------------------------
#
# Submit a job:
#   > just submit               # submit the job, then repeat `just status` (more jobs: just submit v2 4gpu, just submit v3 2gpu)
#
# It works if there are two AppWrappers, autoconf-lora-granite-3-8b-v1-8gpu and a copy
# with a suffix, and the copy's pod is Pending (it can't start without an NVIDIA GPU).
#
# Cleanup:
#   > Ctrl+C                    # in terminals 1 to 3
#   > just delete-jobs
#   > just delete-cluster

set ignore-comments
set dotenv-load

enable_fairgpu           := "true"
fairgpu_policy           := "alpha-fair-thr-resize"
fairgpu_policy_action_on := "continuous"
# do not change - always set fairgpu_resize_nodes to true
fairgpu_resize_nodes     := "true"
url_admission            := "http://127.0.0.1:8766"
url_recommender          := "http://127.0.0.1:8765"

cpus      := "4"
memory    := "6g"
gpu_model := "NVIDIA-A100-SXM4-80GB"
num_nodes := "16"
node_gpus := "8"
queue     := "examples/tuning_queue.yaml"
job       := "examples/appwrapper_lora.yaml"
job_name  := "autoconf-lora-granite-3-8b"

k     := "kubectl --context minikube"
ready := "--for=condition=available --timeout=10m"

# List the recipes
default:
    @just --list --unsorted

# Install command-line tools
tools:
    brew install minikube kubectl helm git go python@3.12 libomp

# Start the minikube cluster
start-cluster:
    minikube start --driver=docker --kubernetes-version=v1.33.1 --cpus={{cpus}} --memory={{memory}}

# Set up the running cluster: operators, queue, policy check
setup-cluster: operators queue test-policy

# Set up the controller: Python packages and build
setup-controller:
    rm -rf bin
    python3.12 -m venv .venv
    .venv/bin/pip install ado-autoconf==1.9.6 ipython
    make build

# Install Kyverno, Kueue, Training Operator and AppWrapper
operators:
    # Kyverno
    helm repo add kyverno https://kyverno.github.io/kyverno/ --force-update
    helm upgrade --install kyverno kyverno/kyverno --kube-context minikube -n kyverno --create-namespace --wait --timeout 10m

    # Kueue
    {{k}} apply --server-side -f https://github.com/kubernetes-sigs/kueue/releases/download/v0.20.3/manifests.yaml
    {{k}} wait deploy --all -n kueue-system {{ready}}

    # Training Operator (PyTorchJob)
    {{k}} apply --server-side -k "github.com/kubeflow/training-operator.git/manifests/overlays/standalone?ref=v1.9.3"
    {{k}} wait deploy --all -n kubeflow {{ready}}

    # AppWrapper
    {{k}} apply --server-side -f https://github.com/project-codeflare/appwrapper/releases/download/v1.2.2/install.yaml
    {{k}} wait deploy --all -n appwrapper-system {{ready}}

    # Restart Kueue so it picks up the new job types
    {{k}} rollout restart deploy/kueue-controller-manager -n kueue-system
    {{k}} rollout status deploy/kueue-controller-manager -n kueue-system --timeout=5m

# Create the namespace, queues, policy and volumes
queue:
    # Retry for up to a minute: Kueue may still be starting after its restart
    for i in 1 2 3 4 5 6; do {{k}} apply -f {{queue}} && exit 0; sleep 10; done; exit 1

# Check that a job without the queue label is rejected
test-policy:
    #!/usr/bin/env bash
    # Retry for up to a minute: a new policy takes a moment to activate
    for i in 1 2 3 4 5 6; do
        out=$(sed '/queue-name:/d' {{job}} | {{k}} apply -n tuning --dry-run=server -f - 2>&1)
        [[ $out == *"need the label"* ]] && { echo "OK: policy blocks jobs without the queue label"; exit 0; }
        sleep 10
    done
    echo "FAILED: expected the policy to block the job, but got:"; echo "$out"; exit 1

# Start the recommender
recommender:
    python3 "${PARENT_REPO:?set it in .env}/internal/recommender/server.py" -v \
        --url "{{url_recommender}}"

# Start the admission server
admission:
    uv run --project "${PARENT_REPO:?set it in .env}/internal/admission" python -m admission_policies.server -v \
        --url "{{url_admission}}" \
        --policy "{{fairgpu_policy}}" \
        --policy-action-on "{{fairgpu_policy_action_on}}" \
        --num-nodes {{num_nodes}} \
        --node-gpus {{node_gpus}} \
        --recommender-url "{{url_recommender}}"

# Start the controller
controller:
    # Don't add the README's --done-label flags: every job would be skipped
    kubectl config use-context minikube
    PATH="$PWD/.venv/bin:$PATH" ./bin/manager \
        --namespaces=tuning \
        --enable-appwrapper=true \
        --enable-pytorchjob=false \
        --unsuspend-derived-jobs=false \
        --default-gpu-model={{gpu_model}} \
        --path-wrapper-script=./cmd/wrapper_autoconf.py \
        --enable-fairgpu={{enable_fairgpu}} \
        --url-fairgpu={{url_admission}} \
        --fairgpu-policy={{fairgpu_policy}} \
        --fairgpu-resize-nodes={{fairgpu_resize_nodes}} \

# Submit a job, e.g. `just submit v2 4gpu` for ...-v2-4gpu with 4 GPUs per pod
submit version="v1" gpus="8gpu":
    sed -E "s/{{job_name}}/&-{{version}}-{{gpus}}/g; s|(nvidia.com/gpu[^0-9]*)[0-9]+|\1{{trim_end_match(gpus, "gpu")}}|" {{job}} | {{k}} apply -n tuning -f -

# Show jobs, pods and the GPU recommendation
status:
    {{k}} get appwrappers,workloads,pytorchjobs,pods -n tuning
    @{{k}} get appwrappers -n tuning -o yaml | grep 'autoconf.ibm.com/recommendation' || echo "No recommendation yet"

# Delete all jobs and their copies
delete-jobs:
    {{k}} delete appwrappers --all -n tuning

# Delete the whole minikube cluster
delete-cluster:
    minikube delete
