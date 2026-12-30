"""Native file producers using catalog parameter and output definitions."""

import gzip
import subprocess
import sys
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import anndata
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pysam
import snapatac2 as snap

from runtime import execute, output
from runtime_fixture import RuntimeFixture
from storage import catalog, database, objects, operations
from storage.database import new_id
from test_formats import MEME


class NativeFilesTest(RuntimeFixture, unittest.TestCase):
    def execute(self, previous=()):
        plan = operations.list_operations(self.db, self.task)
        self.calls = {}
        invoke = execute.invoke

        def capture(tool, parameters):
            operation = plan[len(self.calls)]
            self.calls[operation["id"]] = parameters
            return invoke(tool, parameters)

        with patch.object(output, "write_data", wraps=output.write_data) as writer, \
                patch.object(execute, "invoke", capture):
            records = self.run_plan(plan, previous=previous)
        self.parameters = {op["id"]: op["parameters"] for op in plan}
        self.writes = writer.call_count
        self.assertEqual([op["parameters"] for op in plan],
                         [op["parameters"] for op in operations.list_operations(self.db, self.task)])
        self.assertEqual(objects.load_objects(self.db, self.cid, [r["id"] for r in records]),
                         {r["id"]: r for r in records})
        self.assertEqual(len(objects.list_objects(self.db, self.cid, self.task)), len(records))
        self.files = {}
        for record in records:
            self.assertEqual((record["conversation_id"], record["task_id"]), (self.cid, self.task))
            source = tuple(record["properties"]["source"])
            path = Path(record["path"])
            self.assertEqual(path.parts[:2], ("outputs", self.task))
            self.assertEqual(path.parts[3], source[0])
            self.assertTrue((self.directory / path).is_file())
            self.files[source] = (self.directory / path, record["type"], record["format"])
        self.assertEqual(len(self.files), len(records))
        self.assertEqual({p for p in (self.directory / "outputs").rglob("*") if p.is_file()},
                         {path for path, _, _ in self.files.values()})

        return records

    def check_path(self, operation, parameter, path):
        self.assertEqual(self.calls[operation][parameter], str(path))
        self.assertEqual(self.parameters[operation][parameter],
                         path.relative_to(self.directory).as_posix())

    def cells(self):
        data = anndata.AnnData(np.array([[1., 2.], [3., 4.], [5., 6.]]))
        data.obs["score"] = [1, 3, 5]
        data.uns["pca"] = {"variance_ratio": np.array([0.7, 0.2, 0.06, 0.03, 0.01])}
        data.write_h5ad(self.directory / "uploads/input.h5ad")
        record = objects.create_object(self.db, self.cid, "cells", type="AnnData",
                                       path="uploads/input.h5ad", format="h5ad")
        return {"ref": record["id"]}

    def test_images_html_and_simultaneous_returns(self):
        self.addCleanup(plt.close, "all")
        cells = self.cells()
        histogram = self.add("episcanpy.pl.histogram", adata=cells, key="score",
                              save="outside/histogram", print_statistics=False)
        elbow = self.add("episcanpy.pp.find_elbow", adata=cells, save="elbow.png")
        plot = self.add("snapatac2.pl.valid_cells", values=[1, 2, 3], show=False,
                         out_file="chart.html")
        aggregate = self.add("snapatac2.tl.aggregate_X", adata=cells,
                              groupby=["a", "a", "b"], file="result.h5ad")
        self.execute()
        self.assertEqual(self.writes, 1)  # Only the elbow value needs serialization.
        self.assertNotIn((cells["ref"],), self.files)
        self.assertEqual(len(self.files), 5)
        for op, name in [(histogram, "histogram.png"), (elbow, "elbow.png")]:
            path, kind, fmt = self.files[op, "file", name]
            self.assertEqual((kind, fmt), ("figure", "png"))
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            self.check_path(op, "save", path)
            self.assertEqual(self.parameters[op]["adata"], cells)
        self.assertIsNone(self.loaded[histogram])
        self.assertEqual(self.loaded[elbow], 2)
        self.assertEqual(self.files[elbow,][0].read_text(), "2")
        html, kind, fmt = self.files[plot, "file", "chart.html"]
        self.assertEqual((kind, fmt), ("figure", "html"))
        self.check_path(plot, "out_file", html)
        self.assertIn("Plotly.newPlot", html.read_text())
        self.assertIsNone(self.loaded[plot])
        path, kind, fmt = self.files[aggregate, "file", "result.h5ad"]
        self.assertEqual((kind, fmt), ("AnnData", "h5ad"))
        self.check_path(aggregate, "file", path)
        self.assertEqual(Path(self.loaded[aggregate].filename), path)
        np.testing.assert_array_equal(anndata.read_h5ad(path).X, [[4, 6], [5, 6]])

    def test_show_and_automatic_filename(self):
        self.addCleanup(plt.close, "all")
        cells = self.cells()
        name = "episcanpy.pl.histogram"
        options = dict(adata=cells, key="score", print_statistics=False)
        omitted = self.add(name, **options)
        disabled = self.add(name, **options, save=False)
        null = self.add(name, **options, save=None)
        auto = self.add(name, **options, save=True)
        with chdir(self.root), patch.object(plt, "show") as display:
            self.execute()
        self.assertEqual(display.call_count, 3)
        for op, expected in [(omitted, options), (disabled, dict(options, save=False)),
                             (null, dict(options, save=None))]:
            self.assertIsNone(self.loaded[op])
            self.assertEqual(self.parameters[op], expected)
            self.assertFalse(any(path.name == op for path in self.directory.rglob("*")))
        self.assertIsNone(self.loaded[auto])
        self.assertEqual(set(self.files), {(auto, "file", "figure.png")})
        path, kind, fmt = self.files[auto, "file", "figure.png"]
        self.assertEqual((kind, fmt), ("figure", "png"))
        self.check_path(auto, "save", path)
        self.assertEqual(list(self.root.glob("*.png")), [])

    def test_plot_only_dendrogram(self):
        self.addCleanup(plt.close, "all")
        data = anndata.AnnData(np.array([[1., 2., 3.], [2., 1., 4.], [3., 2., 1.],
                                        [4., 3., 2.], [2., 4., 1.], [1., 3., 2.]]))
        data.obs["group"] = list("aabbcc")
        path = "uploads/groups.h5ad"
        data.write_h5ad(self.directory / path)
        obj = objects.create_object(self.db, self.cid, "groups", type="AnnData",
                                    path=path, format="h5ad")
        plot = self.add("scanpy.pl.dendrogram", adata={"ref": obj["id"]},
                        groupby="group", show=False)
        self.execute()
        self.assertEqual(set(self.files), {(plot,)})
        self.assertEqual(self.files[plot,][1:], ("figure", "png"))
        self.assertNotIn("dendrogram_group", anndata.read_h5ad(self.directory / path).uns)

    def synthetic_bam(self):
        path = self.directory / "uploads/reads.bam"
        header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "chr1", "LN": 100}]}
        with pysam.AlignmentFile(path, "wb", header=header) as bam:
            for cell, start, end in [("A", 1, 12), ("B", 14, 30)]:
                for flag, pos, mate, size in [(99, start, end - 5, end - start),
                                              (147, end - 5, start, start - end)]:
                    read = pysam.AlignedSegment()
                    read.query_name = cell
                    read.flag = flag
                    read.reference_id = read.next_reference_id = 0
                    read.reference_start, read.next_reference_start = pos, mate
                    read.query_sequence = "AAAAA"
                    read.cigarstring = "5M"
                    read.mapping_quality = 60
                    read.template_length = size
                    read.set_tag("CB", cell)
                    bam.write(read)
        record = objects.create_object(self.db, self.cid, "reads", type="path",
                                       path="uploads/reads.bam", format="bam")
        return {"ref": record["id"]}

    def test_multiple_backed_files_and_group_exports(self):
        fragments = "chr1\t1\t12\tA\t1\nchr1\t14\t30\tB\t1\n"
        bam = self.synthetic_bam()
        producer = self.add("snapatac2.pp.make_fragment_file", bam_file=bam,
                             output_file="reads.tsv.gz", barcode_tag="CB",
                             shift_left=0, shift_right=0)
        qc_count = self.add("builtins.len", obj={"ref": producer})
        (self.directory / "uploads/input.bed").write_text(fragments)
        record = objects.create_object(self.db, self.cid, "input", type="path",
                                       path="uploads/input.bed", format="bed")
        fragments_refs = [{"ref": producer, "parameter": "output_file"}, {"ref": record["id"]}]
        imported = self.add("snapatac2.pp.import_fragments", fragment_file=fragments_refs,
                             file=["cells", "cells"], chrom_sizes={"chr1": 100},
                             min_num_fragments=1, n_jobs=1)
        exported = self.add("snapatac2.ex.export_fragments", adata={"ref": imported, "key": 0},
                             groupby=["x", "y"], out_dir="unused", suffix=".bed.gz",
                             compression="gzip")
        select = {"ref": imported, "parameter": "file", "key": 0}
        consumer = self.add("os.path.getsize", filename=select)
        previous = []
        for run in range(2):
            self.loaded = {}
            records = self.execute(previous)
            self.assertEqual(self.writes, 3)  # QC, dictionary length and file size.
            self.assertEqual(len(records), 8)
            qc = self.loaded[producer]
            self.assertIs(self.calls[qc_count]["obj"], qc)
            self.assertEqual(self.loaded[qc_count], len(qc))
            self.assertEqual(qc["sequenced_read_pairs"], 2)
            self.assertEqual(qc["frac_confidently_mapped"], 1)
            self.assertEqual(self.parameters[producer]["bam_file"], bam)
            fragment_path, kind, fmt = self.files[producer, "file", "reads.tsv.gz"]
            self.assertEqual((kind, fmt), ("path", "tsv.gz"))
            self.check_path(producer, "output_file", fragment_path)
            self.assertEqual(self.calls[imported]["fragment_file"], [
                str(fragment_path), str(self.directory / "uploads/input.bed")
            ])
            self.assertEqual(gzip.decompress(fragment_path.read_bytes()).decode(), fragments)
            paths = []
            for index, data in enumerate(self.loaded[imported]):
                with h5py.File(data.filename, "r") as file:
                    self.assertIn("obs", file)
                path, kind, fmt = self.files[imported, "file", f"{index}_cells.h5ad"]
                self.assertEqual((kind, fmt), ("AnnData", "h5ad"))
                self.assertEqual(Path(data.filename), path)
                paths.append(path)
            self.assertEqual(self.calls[imported]["file"], [str(path) for path in paths])
            self.assertEqual(self.parameters[imported]["file"],
                             [path.relative_to(self.directory).as_posix() for path in paths])
            self.assertEqual(self.parameters[imported]["fragment_file"], fragments_refs)
            self.assertEqual(self.parameters[exported]["adata"], {"ref": imported, "key": 0})
            self.assertEqual(self.parameters[consumer]["filename"], select)
            self.assertEqual(self.calls[consumer]["filename"], str(paths[0]))
            self.assertEqual(self.loaded[consumer], paths[0].stat().st_size)
            mapping = self.loaded[exported]
            self.assertEqual(set(mapping), {"x", "y"})
            for group, line in zip(("x", "y"), fragments.splitlines(), strict=True):
                path, kind, fmt = self.files[exported, "file", group + ".bed.gz"]
                self.assertEqual((kind, fmt), ("path", "bed.gz"))
                self.assertEqual(Path(mapping[group]), path)
                self.assertEqual(gzip.decompress(path.read_bytes()).decode().strip(), line)
            self.check_path(exported, "out_dir", path.parent)
            if run:
                old = {tuple(r["properties"]["source"]): r for r in previous}
                for record in records:
                    prior = old[tuple(record["properties"]["source"])]
                    self.assertEqual(prior["id"], record["id"])
                    self.assertNotEqual(Path(prior["path"]).parts[2], Path(record["path"]).parts[2])
                    self.assertFalse((self.directory / prior["path"]).exists())
            else:
                self.check_compressed_h5ad(paths[0])
            previous = records

    def check_compressed_h5ad(self, path):
        with h5py.File(path, "r") as handle:
            data = handle["obsm/fragment_paired/data"]
            filters = data.id.get_create_plist()
            codes = [filters.get_filter(i)[0] for i in range(filters.get_nfilters())]
            self.assertIn(32001, codes)  # Blosc on the fragment payload.
        result = subprocess.run([sys.executable, "-B", "-c", """
import sys
from pathlib import Path
from science.formats.readers import read_data

assert "hdf5plugin" not in sys.modules
data = read_data(Path(sys.argv[1]), "h5ad", "AnnData")
assert list(data.obs_names) == ["A", "B"]
assert data.obs["n_fragment"].tolist() == [1, 1]
fragments = data.obsm["fragment_paired"]
assert fragments.indices.tolist() == [1, 14]
assert fragments.data.tolist() == [11, 16]
""", str(path)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_meme_reuse(self):
        upload = self.directory / "uploads/input.meme"
        upload.write_text(MEME)
        obj = objects.create_object(self.db, self.cid, "motifs", type="motifs",
                                    format="meme", path="uploads/input.meme")
        resource = new_id()
        shared = self.root / "resources/shared.meme"
        shared.parent.mkdir()
        shared.write_text(MEME)
        catalog.insert_resources(self.db, [dict(id=resource, summary="motifs", type="motifs",
                                               path="shared.meme", format="meme",
                                               properties={}, source={})])
        refs = [obj["id"], resource]
        for ref in refs:
            self.add("builtins.len", obj={"ref": ref})
        direct = self.add("snapatac2.read_motifs", filename={"ref": obj["id"]})
        refs.append(direct)
        counts = [self.add("builtins.len", obj={"ref": ref}) for ref in refs]
        self.execute()
        self.assertEqual(self.writes, 5)
        self.assertEqual(len(self.files), 5)
        for ref, count in zip(refs, counts, strict=True):
            motif, = self.loaded[ref]
            self.assertIsInstance(motif, snap.PyDNAMotif)
            self.assertEqual(motif.id, "M1")
            self.assertGreater(motif.info_content(), 0)
            self.assertEqual(self.files[count,][0].read_text(), "1")
        self.assertEqual(objects.load_objects(self.db, self.cid, obj["id"])[obj["id"]], obj)
        self.assertEqual(catalog.load_resources(self.db, resource)[resource]["path"], "shared.meme")
        self.assertEqual(upload.read_text(), shared.read_text())

    def test_imputation_filenames_and_downstream_file_reference(self):
        import episcanpy as epi

        cells = self.cells()
        source = self.directory / "uploads/input.h5ad"
        data = anndata.read_h5ad(source)
        data.X[0, 0] = np.nan
        data.write_h5ad(source)
        options = dict(number_cell_covered=1, copy=True)
        cases = []
        for index, name in enumerate(("imputed", "imputed.h5ad", "sample_data.h5ad")):
            direct_dir = self.root / str(index)
            direct_dir.mkdir()
            expected = epi.pp.imputation_met(data.copy(), save=str(direct_dir / name), **options)
            filename = name.removesuffix(".h5ad") + ".h5ad"
            self.assertEqual([p.name for p in direct_dir.iterdir()], [filename])
            op = self.add("episcanpy.pp.imputation_met", adata=cells, save=name, **options)
            cases.append((op, filename, expected))
        producer = cases[0][0]
        reference = {"ref": producer, "parameter": "save"}
        reader = self.add("anndata.read_h5ad", filename=reference)
        self.records[cells["ref"]] = objects.list_objects(self.db, self.cid)[0]
        self.tools = {tool["id"]: tool for tool in self.tools.values()}
        statements = []
        connect = database.sqlite3.connect

        def trace(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_trace_callback(lambda sql: statements.append(sql.strip()))
            return db

        with patch.object(database.sqlite3, "connect", side_effect=trace) as connections, \
                patch.object(operations, "encode_json", wraps=operations.encode_json) as encode:
            self.execute()
        self.assertEqual(connections.call_count, 1)
        self.assertFalse(any(sql.startswith("SELECT") for sql in statements))
        updates = [sql for sql in statements if sql.startswith("UPDATE")]
        self.assertEqual(len(updates), 10)
        self.assertEqual(statements.count("COMMIT"), 6)
        paths = [sql for sql in updates if "parameters =" in sql]
        self.assertEqual(len(paths), 3)
        self.assertTrue(all("status = 'completed'" in sql and "completed_at =" in sql
                            for sql in paths))
        metadata = [call.args[0] for call in encode.call_args_list
                    if set(call.args[0]) <= {"defaults", "software"}]
        self.assertEqual(len(metadata), sum("execution =" in sql for sql in updates))
        self.assertEqual(encode.call_count - len(metadata), 3)
        for op, filename, expected in cases:
            path, kind, fmt = self.files[op, "file", filename]
            self.assertEqual((kind, fmt), ("AnnData", "h5ad"))
            self.check_path(op, "save", path)
            relative = path.relative_to(self.directory).as_posix()
            self.assertEqual(self.parameters[op], dict(adata=cells, **options, save=relative))
            result = self.loaded[op]
            self.assertIsInstance(result, anndata.AnnData)
            np.testing.assert_allclose(result.X, expected.X)
            np.testing.assert_array_equal(result.obs["coverage_cells"], [1, 2, 2])
        self.assertEqual(self.parameters[reader]["filename"], reference)
        self.assertEqual(self.writes, 2)  # Modified input and explicit read-back.
        self.assertEqual(set(self.files), {(cells["ref"],), (reader,)} |
                         {(op, "file", filename) for op, filename, _ in cases})
        annotated = anndata.read_h5ad(self.files[cells["ref"],][0])
        np.testing.assert_array_equal(annotated.obs["coverage_cells"], [1, 2, 2])
        saved = self.files[producer, "file", "imputed.h5ad"][0]
        self.assertEqual(self.calls[reader]["filename"], str(saved))
        np.testing.assert_allclose(self.loaded[reader].X, cases[0][2].X)
