package inference

import (
	"context"
	"testing"

	"github.com/moby/buildkit/client/llb"
	"github.com/moby/buildkit/solver/pb"
)

func TestParseHuggingFaceURL(t *testing.T) {
	tests := []struct {
		name     string
		source   string
		wantURL  string
		wantName string
		wantErr  bool
	}{
		{
			name:     "file on default branch",
			source:   "huggingface://org/repo/root.gguf",
			wantURL:  "https://huggingface.co/org/repo/resolve/main/root.gguf",
			wantName: "root.gguf",
		},
		{
			name:     "file on explicit branch",
			source:   "huggingface://org/repo/v1.0/tagged.gguf",
			wantURL:  "https://huggingface.co/org/repo/resolve/v1.0/tagged.gguf",
			wantName: "tagged.gguf",
		},
		{
			name:     "nested file on explicit main branch",
			source:   "huggingface://org/repo/main/onnx/model.onnx",
			wantURL:  "https://huggingface.co/org/repo/resolve/main/onnx/model.onnx",
			wantName: "model.onnx",
		},
		{
			name:     "deeply nested file on explicit branch",
			source:   "huggingface://org/repo/v1.0/en/en_US/voice.onnx",
			wantURL:  "https://huggingface.co/org/repo/resolve/v1.0/en/en_US/voice.onnx",
			wantName: "voice.onnx",
		},
		{
			name:    "repository without file",
			source:  "huggingface://org/repo",
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			gotURL, gotName, err := ParseHuggingFaceURL(tt.source)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ParseHuggingFaceURL() error = %v, wantErr %t", err, tt.wantErr)
			}
			if gotURL != tt.wantURL {
				t.Errorf("URL = %q, want %q", gotURL, tt.wantURL)
			}
			if gotName != tt.wantName {
				t.Errorf("model name = %q, want %q", gotName, tt.wantName)
			}
		})
	}
}

func TestHandleHuggingFaceNestedFile(t *testing.T) {
	const (
		source       = "huggingface://org/repo/main/weights/nested.onnx"
		wantURL      = "https://huggingface.co/org/repo/resolve/main/weights/nested.onnx"
		wantFilename = "nested.onnx"
	)

	state, err := handleHuggingFace(source, llb.Scratch())
	if err != nil {
		t.Fatalf("handleHuggingFace() error = %v", err)
	}
	definition, err := state.Marshal(context.Background())
	if err != nil {
		t.Fatalf("marshal Hugging Face download: %v", err)
	}

	var downloads, copies int
	for _, graphOp := range decodeInferenceDefinition(t, definition) {
		if download := graphOp.op.GetSource(); download != nil {
			downloads++
			if download.Identifier != wantURL {
				t.Errorf("download URL = %q, want %q", download.Identifier, wantURL)
			}
			if got := download.Attrs[pb.AttrHTTPFilename]; got != wantFilename {
				t.Errorf("download filename = %q, want %q", got, wantFilename)
			}
		}
		file := graphOp.op.GetFile()
		if file == nil {
			continue
		}
		for _, action := range file.Actions {
			if copied := action.GetCopy(); copied != nil {
				copies++
				if want := "/models/" + wantFilename; copied.Dest != want {
					t.Errorf("model destination = %q, want %q", copied.Dest, want)
				}
			}
		}
	}
	if downloads != 1 || copies != 1 {
		t.Errorf("downloads = %d, copies = %d, want one of each", downloads, copies)
	}
}
