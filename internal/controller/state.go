package controller

import (
	"context"
	"fmt"
	"time"

	kubeflowv1 "github.com/kubeflow/training-operator/pkg/apis/kubeflow.org/v1"
	awv1beta2 "github.com/project-codeflare/appwrapper/api/v1beta2"
	corev1 "k8s.io/api/core/v1"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/types"
	resourcehelper "k8s.io/component-helpers/resource"
	"sigs.k8s.io/controller-runtime/pkg/client"
	kueue "sigs.k8s.io/kueue/apis/kueue/v1beta2"
)

const (
	gpuResource = corev1.ResourceName("nvidia.com/gpu")
	jobUIDLabel = "kueue.x-k8s.io/job-uid"
	queueLabel  = "kueue.x-k8s.io/queue-name"
)

type State struct {
	Job     FairGPUJob   // the current job, including its ClusterQueue's GPU quota
	Pending []ClusterJob // without the new job, in no particular order, in all ClusterQueues
	Running []ClusterJob // jobs that already hold GPU quota (running or about to start), in all ClusterQueues
}

// GetClusterState returns the cluster state for one job.
// appWrapper has the queue label and UID; job, the PyTorchJob inside it, gives the GPUs and workers.
func GetClusterState(ctx context.Context, client client.Reader, appWrapper *awv1beta2.AppWrapper, job *kubeflowv1.PyTorchJob) (State, error) {
	var workloads kueue.WorkloadList
	if err := client.List(ctx, &workloads); err != nil {
		return State{}, fmt.Errorf("listing workloads: %w", err)
	}
	cqs, err := clusterQueueByLocalQueue(ctx, client)
	if err != nil {
		return State{}, err
	}
	submitTimes, err := submitTimeByJob(ctx, client)
	if err != nil {
		return State{}, err
	}
	originals, err := originalByCopy(ctx, client, submitTimes)
	if err != nil {
		return State{}, err
	}
	hasCopy := map[string]bool{}
	for _, original := range originals {
		hasCopy[original] = true
	}
	// A job and its copy are one job, known by the UID of the original.
	originalID := func(uid string) string {
		if original, ok := originals[uid]; ok {
			return original
		}
		return uid
	}

	queue := types.NamespacedName{Namespace: appWrapper.Namespace, Name: appWrapper.Labels[queueLabel]}
	currCQ, ok := cqs[queue]
	if !ok {
		return State{}, fmt.Errorf("%s/%s: LocalQueue %q not found", appWrapper.Namespace, appWrapper.Name, queue.Name)
	}
	currJobID := originalID(string(appWrapper.UID))
	currGPUs, currWorkers := jobGPUs(job)
	curr := FairGPUJob{JobID: currJobID, GPUs: currGPUs, Workers: currWorkers, ClusterQueue: currCQ}

	var (
		pending, running []ClusterJob
		waiting          []*kueue.Workload
		isRunning        = map[string]bool{}
	)

	// 1. Running jobs
	// Anything holding quota counts, including Workloads with QuotaReserved that still wait for admission checks
	for i := range workloads.Items {
		workload := &workloads.Items[i]
		// workload finished already
		if apimeta.IsStatusConditionTrue(workload.Status.Conditions, kueue.WorkloadFinished) {
			continue
		}

		// workload still waiting to be admitted
		if workload.Status.Admission == nil || !apimeta.IsStatusConditionTrue(workload.Status.Conditions, kueue.WorkloadQuotaReserved) {
			waiting = append(waiting, workload)
			continue
		}

		// workload is running
		id, cq := originalID(workloadJobID(workload)), string(workload.Status.Admission.ClusterQueue)
		isRunning[id] = true
		if gpus := admittedGPUs(workload); gpus > 0 {
			running = append(running, ClusterJob{JobID: id, GPUs: gpus, SubmitS: submitTime(workload, id, submitTimes), ClusterQueue: cq})
		}
	}

	// 2. Pending jobs
	// There may be no QuotaReserved condition yet, so "pending" means "not holding quota", not "condition is False"
	for _, workload := range waiting {
		uid := workloadJobID(workload)
		if hasCopy[uid] {
			continue // replaced by its copy
		}
		id := originalID(uid)
		cq, hasCQ := cqs[types.NamespacedName{Namespace: workload.Namespace, Name: string(workload.Spec.QueueName)}]
		gpus := requestedGPUs(workload)
		if id == currJobID {
			continue // returned as State.Job
		}
		// Skip Workloads that cannot be admitted, and the scale-up slice of an
		// elastic job that is already running.
		deactivated := workload.Spec.Active != nil && !*workload.Spec.Active
		if !hasCQ || deactivated || isRunning[id] || gpus == 0 {
			continue
		}
		pending = append(pending, ClusterJob{JobID: id, GPUs: gpus, SubmitS: submitTime(workload, id, submitTimes), ClusterQueue: cq})
	}

	curr.ClusterQueueQuota, err = gpuQuota(ctx, client, curr.ClusterQueue)
	if err != nil {
		return State{}, err
	}
	return State{Job: curr, Pending: pending, Running: running}, nil
}

func JobExecTime(ctx context.Context, c client.Reader, aw *awv1beta2.AppWrapper) (*time.Duration, error) {
	var workloads kueue.WorkloadList
	if err := c.List(ctx, &workloads, client.InNamespace(aw.Namespace),
		client.MatchingLabels{jobUIDLabel: string(aw.UID)}); err != nil {
		return nil, fmt.Errorf("listing workloads: %w", err)
	}
	for i := range workloads.Items {
		conditions := workloads.Items[i].Status.Conditions
		if !apimeta.IsStatusConditionTrue(conditions, kueue.WorkloadAdmitted) {
			continue
		}
		start := apimeta.FindStatusCondition(conditions, kueue.WorkloadAdmitted).LastTransitionTime.Time
		end := time.Now() // Kueue may not have marked it as finished yet
		if finished := apimeta.FindStatusCondition(conditions, kueue.WorkloadFinished); finished != nil {
			end = finished.LastTransitionTime.Time
		}
		ran := max(0, end.Sub(start)) // the server rejects negative durations
		return &ran, nil
	}
	return nil, nil
}

func GetGPUNodes(ctx context.Context, client client.Reader) (map[string]int, error) {
	var nodes corev1.NodeList
	if err := client.List(ctx, &nodes); err != nil {
		return nil, fmt.Errorf("listing nodes: %w", err)
	}
	out := map[string]int{}
	for _, n := range nodes.Items {
		if gpus := gpuCount(n.Status.Allocatable); gpus > 0 {
			out[n.Name] = gpus
		}
	}
	return out, nil
}

func appWrapperJobID(aw *awv1beta2.AppWrapper) string {
	return string(aw.UID)
}

func workloadJobID(workload *kueue.Workload) string {
	if uid := workload.Labels[jobUIDLabel]; uid != "" {
		return uid
	}
	return string(workload.UID)
}

func jobGPUs(job *kubeflowv1.PyTorchJob) (gpus, workers int) {
	for _, rs := range job.Spec.PyTorchReplicaSpecs {
		if rs == nil {
			continue
		}
		replicas := 1 // the default when unset
		if rs.Replicas != nil {
			replicas = int(*rs.Replicas)
		}
		if perPod := podGPUs(rs.Template.Spec); perPod > 0 {
			gpus += perPod * replicas
			workers += replicas
		}
	}
	return gpus, workers
}

func requestedGPUs(workload *kueue.Workload) int {
	gpus := 0
	for i := range workload.Spec.PodSets {
		ps := &workload.Spec.PodSets[i]
		gpus += podGPUs(ps.Template.Spec) * int(ps.Count)
	}
	return gpus
}

func admittedGPUs(workload *kueue.Workload) int {
	gpus := 0
	for _, psa := range workload.Status.Admission.PodSetAssignments {
		// resourceUsage is already the total for the pod set, so don't multiply by count
		gpus += gpuCount(psa.ResourceUsage)
	}
	return gpus
}

func podGPUs(spec corev1.PodSpec) int {
	spec = *spec.DeepCopy()
	useLimits := func(cs []corev1.Container) {
		for i := range cs {
			res := &cs[i].Resources
			limit, hasLimit := res.Limits[gpuResource]
			if _, hasRequest := res.Requests[gpuResource]; hasLimit && !hasRequest {
				if res.Requests == nil {
					res.Requests = corev1.ResourceList{}
				}
				res.Requests[gpuResource] = limit
			}
		}
	}
	// Jobs often set GPUs only under limits. Kubernetes copies them to requests
	// when it creates the pod, so do the same here.
	useLimits(spec.InitContainers)
	useLimits(spec.Containers)
	return gpuCount(resourcehelper.PodRequests(&corev1.Pod{Spec: spec}, resourcehelper.PodResourcesOptions{}))
}

func gpuCount(rl corev1.ResourceList) int {
	q := rl[gpuResource]
	return int(q.Value())
}

func clusterQueueByLocalQueue(ctx context.Context, c client.Reader) (map[types.NamespacedName]string, error) {
	var lqs kueue.LocalQueueList
	if err := c.List(ctx, &lqs); err != nil {
		return nil, fmt.Errorf("listing local queues: %w", err)
	}
	out := make(map[types.NamespacedName]string, len(lqs.Items))
	for i := range lqs.Items {
		lq := &lqs.Items[i]
		out[client.ObjectKeyFromObject(lq)] = string(lq.Spec.ClusterQueue)
	}
	return out, nil
}

func submitTimeByJob(ctx context.Context, client client.Reader) (map[string]int64, error) {
	var jobs kubeflowv1.PyTorchJobList
	if err := client.List(ctx, &jobs); err != nil {
		return nil, fmt.Errorf("listing PyTorchJobs: %w", err)
	}
	out := make(map[string]int64, len(jobs.Items))
	for i := range jobs.Items {
		out[string(jobs.Items[i].UID)] = jobs.Items[i].CreationTimestamp.Unix()
	}
	return out, nil
}

func originalByCopy(ctx context.Context, client client.Reader, submitTimes map[string]int64) (map[string]string, error) {
	var aws awv1beta2.AppWrapperList
	if err := client.List(ctx, &aws); err != nil {
		return nil, fmt.Errorf("listing AppWrappers: %w", err)
	}
	out := map[string]string{}
	for i := range aws.Items {
		aw := &aws.Items[i]
		submitTimes[string(aw.UID)] = aw.CreationTimestamp.Unix()
		for _, ref := range aw.OwnerReferences {
			if ref.Kind == "AppWrapper" {
				out[string(aw.UID)] = string(ref.UID)
			}
		}
	}
	return out, nil
}

func submitTime(workload *kueue.Workload, id string, byJob map[string]int64) float64 {
	if t, ok := byJob[id]; ok {
		return float64(t)
	}
	return float64(workload.CreationTimestamp.Unix())
}

func gpuQuota(ctx context.Context, c client.Reader, cqName string) (int, error) {
	var cq kueue.ClusterQueue
	if err := c.Get(ctx, client.ObjectKey{Name: cqName}, &cq); err != nil {
		return 0, fmt.Errorf("getting cluster queue %q: %w", cqName, err)
	}
	total := 0
	for _, rg := range cq.Spec.ResourceGroups {
		for _, flavor := range rg.Flavors {
			for _, r := range flavor.Resources {
				if r.Name == gpuResource {
					total += int(r.NominalQuota.Value())
				}
			}
		}
	}
	return total, nil
}
