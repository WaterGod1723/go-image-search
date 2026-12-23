// Command exportteacher runs the go-image-search ranking engine as a teacher
// over a batch of query images and exports top-K teacher rankings as JSONL,
// for offline knowledge distillation into a Python student network.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"log"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"go-image-search/internal/imageproc"
	"go-image-search/internal/nnengine"
)

type querySpec struct {
	File   string `json:"file"`
	Target string `json:"target"`
}

type hitOut struct {
	ID    string  `json:"id"`
	Score float64 `json:"score"`
	Rank  int     `json:"rank"`
}

type resultOut struct {
	File        string   `json:"file"`
	Target      string   `json:"target"`
	TargetRank  int      `json:"target_rank"`
	TargetScore float64  `json:"target_score"`
	Hits        []hitOut `json:"hits"`
}

func main() {
	libDir := flag.String("lib", "", "directory of clean reference images (filenames without ext = icon id)")
	indexPath := flag.String("index", "", "index cache path (reused if present)")
	queriesDir := flag.String("queries", "", "directory of query PNG images")
	manifest := flag.String("manifest", "", "optional gentest manifest.json (maps image filename -> src filename)")
	specFile := flag.String("specs", "", "optional JSONL of {file,target}; overrides queriesDir/manifest")
	top := flag.Int("top", 30, "number of top teacher hits to export")
	weights := flag.String("weights", "weights.gob", "MLP weights file")
	outPath := flag.String("out", "teacher.jsonl", "output JSONL path")
	workers := flag.Int("workers", 8, "parallel query workers")
	flag.Parse()

	if *libDir == "" || *indexPath == "" {
		log.Fatal("missing -lib or -index")
	}
	e := nnengine.New(*weights)
	t0 := time.Now()
	if err := e.LoadIndex(*indexPath); err != nil || e.Len() == 0 {
		if err := e.BuildIndex(*libDir, *indexPath); err != nil {
			log.Fatalf("build index: %v", err)
		}
	}
	log.Printf("teacher index ready: %d refs (%.1fs)", e.Len(), time.Since(t0).Seconds())

	specs, err := loadSpecs(*queriesDir, *manifest, *specFile)
	if err != nil {
		log.Fatal(err)
	}
	if len(specs) == 0 {
		log.Fatal("no queries")
	}
	total := len(specs)
	outFile, err := os.Create(*outPath)
	if err != nil {
		log.Fatal(err)
	}
	defer outFile.Close()
	bw := bufio.NewWriter(outFile)
	defer bw.Flush()
	var mu sync.Mutex
	jobs := make(chan int)
	var wg sync.WaitGroup
	nWorkers := *workers
	if nWorkers < 1 {
		nWorkers = 1
	}
	var done int
	var hit1, hit5 int
	start := time.Now()
	for w := 0; w < nWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for qi := range jobs {
				sp := specs[qi]
				res := resultOut{File: sp.File, Target: sp.Target, TargetRank: -1}
				img, err := loadImage(sp.File)
				if err == nil {
					hits, err := e.Search(img, *top)
					if err == nil {
						for i, h := range hits {
							id := strings.TrimSuffix(filepath.Base(h.Name), filepath.Ext(h.Name))
							res.Hits = append(res.Hits, hitOut{ID: id, Score: h.RankScore, Rank: i + 1})
							if id == sp.Target {
								res.TargetRank = i + 1
								res.TargetScore = h.RankScore
							}
						}
					}
				}
				b, _ := json.Marshal(res)
				mu.Lock()
				bw.Write(b)
				bw.WriteByte('\n')
				done++
				if res.TargetRank == 1 {
					hit1++
				}
				if res.TargetRank > 0 && res.TargetRank <= 5 {
					hit5++
				}
				if done%200 == 0 {
					log.Printf("teacher %d/%d (%.1f q/s)", done, total, float64(done)/time.Since(start).Seconds())
				}
				mu.Unlock()
			}
		}()
	}
	for i := range specs {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	bw.Flush()
	el := time.Since(start).Seconds()
	fmt.Printf("wrote %d teacher results -> %s (%.1fs, %.1f q/s, target top1=%d/%d top5=%d/%d)\n",
		total, *outPath, el, float64(total)/el, hit1, total, hit5, total)
}

func loadImage(p string) (image.Image, error) { return imageproc.Load(p) }

func loadSpecs(queriesDir, manifestPath, specFile string) ([]querySpec, error) {
	if specFile != "" {
		f, err := os.Open(specFile)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		var out []querySpec
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			var sp querySpec
			if err := json.Unmarshal([]byte(line), &sp); err != nil {
				return nil, err
			}
			// relative file paths resolved against queriesDir
			if queriesDir != "" && !filepath.IsAbs(sp.File) {
				sp.File = filepath.Join(queriesDir, sp.File)
			}
			if sp.Target == "" {
				sp.Target = strings.TrimSuffix(filepath.Base(sp.File), filepath.Ext(sp.File))
			}
			out = append(out, sp)
		}
		sort.SliceStable(out, func(i, j int) bool { return out[i].File < out[j].File })
		return out, sc.Err()
	}
	if queriesDir == "" || manifestPath == "" {
		return nil, fmt.Errorf("need -specs or -queries+-manifest")
	}
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return nil, err
	}
	type item struct {
		Image string `json:"image"`
		Src   string `json:"src"`
	}
	var items []item
	var obj struct {
		Queries []item `json:"queries"`
	}
	if err := json.Unmarshal(raw, &obj); err == nil && len(obj.Queries) > 0 {
		items = obj.Queries
	} else if err := json.Unmarshal(raw, &items); err != nil {
		return nil, err
	}
	var out []querySpec
	for _, q := range items {
		if q.Image == "" {
			continue
		}
		out = append(out, querySpec{
			File:   filepath.Join(queriesDir, q.Image),
			Target: strings.TrimSuffix(filepath.Base(q.Src), filepath.Ext(q.Src)),
		})
	}
	return out, nil
}
