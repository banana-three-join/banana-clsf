package main

import (
	"fmt"
	"io/fs"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"

	murmur3 "github.com/spaolacci/murmur3"
)

/*
	TODO:
		should divide values
		could it be more efficient?
		logs to reduce noise
*/

const (
	VSize      = 4096
	Acceptance = 0.80 // num from 0 to 1 which indicates similarity from one
)

var Seed = rand.New(rand.NewSource(99)).Uint32()

type Vector [VSize]float64

func main() {

	catA := "./datasets/category_a"
	a, err := SetsToMatrix(catA)
	catB := "./datasets/category_b"
	b, err := SetsToMatrix(catB)

	corpus := append(a, b...)

	if err != nil {
		fmt.Printf("%v", err)
		panic(err)
	}

	wb := make([]Vector, len(b))

	idf := CalcInverseDocFreq(corpus)
	for i, v := range b {
		tf := CalcTermFreq(v)
		for j, w := range tf {
			wb[i][j] = w * idf[j]
		}
	}

	cent := CalcCentroid(wb)

	for i, v := range a {
		wa := Vector{}

		tf := CalcTermFreq(v)
		for j := range VSize {
			wa[j] = tf[j] * idf[j]
		}

		acc := CalcCosineSimilarity(wa, cent)
		if acc > Acceptance {
			fmt.Printf("%vth item of input category matches pattern of the category compared against", i)
		}
	}
}

// should rename into something more explanatory
func SetsToMatrix(root string) ([]Vector, error) {
	m := make([]Vector, 0)

	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if !d.IsDir() {
			b, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			//can improve by creating an array of strings so strings.builder s up until whitespace and don't start until the next whitespace
			email := string(b)
			tokens := Tokenize(email)
			h := Vectorize(tokens)
			m = append(m, h)
		}
		return nil
	})

	if err != nil {
		return nil, err
	}

	return m, nil
}

func Tokenize(s string) []string {
	return strings.Fields(strings.ToUpper(s))
}

func Vectorize(tokens []string) Vector {
	v := Vector{}

	for _, t := range tokens {
		h := Hash(t)
		i := GetIndexFromHash(h)
		v[i]++
	}

	return v
}

func Hash(s string) uint64 {
	return murmur3.Sum64WithSeed([]byte(s), Seed)
}

func GetIndexFromHash(h uint64) int {
	return int(h % VSize)
}

func CalcCosineSimilarity(a, b Vector) float64 {
	var f float64
	var dot float64
	var magnA float64
	var magnB float64

	for i := range VSize {
		dot += a[i] * (b[i])
		magnA += math.Pow(a[i], 2)
		magnB += math.Pow(b[i], 2)
	}

	if magnA == 0 || magnB == 0 {
		return 0
	}

	magnA = math.Sqrt(magnA)
	magnB = math.Sqrt(magnB)

	f = dot / (magnA * magnB)
	return f
}

func CalcCentroid(m []Vector) (cent Vector) {
	for _, vec := range m {
		for i := range VSize {
			cent[i] += vec[i]
		}
	}

	return cent
}

func CalcTermFreq(v Vector) (tf Vector) {
	var total float64
	total = Reduce(total, v[:], func(a, b float64) float64 {
		return a + b
	})
	for i, w := range v {
		tf[i] = w / total
	}
	return
}

func CalcInverseDocFreq(m []Vector) (idf Vector) {
	n := float64(len(m))
	var nt Vector

	for _, vec := range m {
		for i := range VSize {
			if vec[i] > 0 {
				nt[i]++
			}
		}
	}

	for i := range VSize {
		idf[i] = 1
		if nt[i] > 0 {
			idf[i] += math.Log((1 + n) / (1 + nt[i]))
		}
	}

	return
}

func Reduce[T, M any](initial T, r []M, f func(T, M) T) T {
	acc := initial
	for _, cur := range r {
		acc = f(acc, cur)
	}
	return acc
}
