package controller

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"
)

type FairGPUJob struct {
	JobID             string           `json:"job_id"`
	GPUs              int              `json:"gpus"`
	Workers           int              `json:"nodes"`
	ClusterQueue      string           `json:"vc"`
	ClusterQueueQuota int              `json:"vc_quota"`
	Training          *FairGPUTraining `json:"training,omitempty"`
}

type FairGPUTraining struct {
	ModelName       string `json:"model_name"`
	Method          string `json:"method"`
	TokensPerSample int    `json:"tokens_per_sample"`
	BatchSize       int    `json:"batch_size"`
}

type ClusterJob struct {
	JobID        string  `json:"job_id"`
	GPUs         int     `json:"gpus"`
	SubmitS      float64 `json:"submit_s"`
	ClusterQueue string  `json:"vc"`
}

type FairGPUInput struct {
	Job       FairGPUJob   `json:"job"`
	Pending   []ClusterJob `json:"pending"` // in queue order, without the new job
	Running   []ClusterJob `json:"running"`
	QuotaGPUs *int         `json:"quota_gpus,omitempty"` // quota of the job's ClusterQueue
}

type FairGPU interface {
	GetRecommendation(ctx context.Context, input FairGPUInput) (*RecommendationResult, error)
	// JobFinished reports a job that ended and how long it ran (nil if it never started).
	// The server needs it for every job, to free its memory and to learn the average job duration.
	JobFinished(ctx context.Context, jobID string, ran *time.Duration) error
}

type FairGPUClient struct {
	URL         string // e.g. http://127.0.0.1:8766
	HTTP        *http.Client
	Policy      string
	ResizeNodes bool

	answers sync.Map // job ID -> admitAnswer
}

type admitAnswer struct {
	GPUs    int    `json:"gpus"`
	Workers int    `json:"nodes"`
	Reason  string `json:"reason"`
}

const answerTTL = 10 * time.Second

var _ FairGPU = (*FairGPUClient)(nil)

func NewFairGPUInput(input MinGPURecommenderInput, state *State) FairGPUInput {
	job := state.Job
	var quotaGPUs *int // nil means no quota
	if job.ClusterQueueQuota > 0 {
		quotaGPUs = &job.ClusterQueueQuota
	}

	// The server rejects empty fields. Without Training, the job keeps its size.
	if input.ModelName != "" && input.Method != "" && input.TokensPerSample > 0 && input.BatchSize > 0 {
		job.Training = &FairGPUTraining{
			ModelName:       input.ModelName,
			Method:          input.Method,
			TokensPerSample: input.TokensPerSample,
			BatchSize:       input.BatchSize,
		}
	}
	return FairGPUInput{Job: job, Pending: state.Pending, Running: state.Running, QuotaGPUs: quotaGPUs}
}

func (c *FairGPUClient) GetRecommendation(ctx context.Context, input FairGPUInput) (*RecommendationResult, error) {
	// A job without GPUs has nothing to resize, and the server rejects its 0 nodes
	if input.Job.GPUs == 0 {
		return &RecommendationResult{CanRecommend: false}, nil
	}
	
	now := float64(time.Now().Unix())
	for _, job := range input.Pending {
		now = max(now, job.SubmitS) // the clock of the API server can be ahead
	}
	// The server rejects null lists
	input.Pending = append([]ClusterJob{}, input.Pending...)
	input.Running = append([]ClusterJob{}, input.Running...)
	body := struct {
		NowS        float64 `json:"now_s"`
		Policy      string  `json:"policy"`
		ResizeNodes bool    `json:"resize_nodes"`
		FairGPUInput
	}{now, c.Policy, c.ResizeNodes, input}

	answer, err := c.admit(ctx, input.Job.JobID, body)
	if err != nil {
		return nil, err
	}
	switch answer.Reason {
	case "resized", "kept", "no-contention":
		return &RecommendationResult{
			CanRecommend: true,
			Requirements: &ResourceRequirements{
				Workers:         answer.Workers,
				GPUs:            answer.GPUs / answer.Workers,
				CanRecommend:    true,
				AdmissionPolicy: "FairGPU",
			},
		}, nil
	default: // no throughput for the job, or the recommendation service failed
		return &RecommendationResult{CanRecommend: false}, nil
	}
}

// admit reuses a recent answer for the same job (Reconcile may run twice)
func (c *FairGPUClient) admit(ctx context.Context, jobID string, body any) (admitAnswer, error) {
	if v, ok := c.answers.Load(jobID); ok {
		return v.(admitAnswer), nil
	}
	var answer admitAnswer
	if err := c.post(ctx, "/jobs/admit", body, &answer); err != nil {
		return answer, err
	}
	c.answers.Store(jobID, answer)
	time.AfterFunc(answerTTL, func() { c.answers.Delete(jobID) })
	return answer, nil
}

// JobFinished reports a job that ended and how long it ran (nil if it never started).
// The server needs it for every job, to free its memory and to learn the average job duration.
func (c *FairGPUClient) JobFinished(ctx context.Context, jobID string, ran *time.Duration) error {
	c.answers.Delete(jobID)
	body := struct {
		JobID     string   `json:"job_id"`
		DurationS *float64 `json:"duration_s"`
	}{JobID: jobID}
	if ran != nil {
		seconds := ran.Seconds()
		body.DurationS = &seconds
	}
	return c.post(ctx, "/jobs/finished", body, &struct{}{})
}

func (c *FairGPUClient) post(ctx context.Context, path string, body, answer any) error {
	data, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.URL+path, bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("admission server %s: %s: %s", path, resp.Status, msg)
	}
	return json.NewDecoder(resp.Body).Decode(answer)
}
