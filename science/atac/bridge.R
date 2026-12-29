# 固定的 Python 工具选择原生函数。中间文件仅在本次调用的临时目录存活。
q <- jsonlite::fromJSON("request.json", simplifyVector=FALSE)
options(digits=17)
library(Matrix)
fn <- q$fn
kw <- lapply(q$options, function(v) if (is.list(v) && is.null(names(v))) unlist(v) else v)
if (!is.null(q$seed)) set.seed(q$seed)
readtab <- function(name, types=NA) read.csv(paste0(name,".csv"), check.names=FALSE,
    colClasses=types, stringsAsFactors=FALSE, na.strings="__NA__")
save_table <- function(x, name="result", ids=rownames(x)) {
    tab <- as.data.frame(x, optional=TRUE)
    if (!is.null(ids)) tab <- data.frame("_id"=ids, tab, check.names=FALSE)
    write.csv(tab, paste0("out-",name,".csv"), row.names=FALSE, na="__NA__")
}
has_matrix <- function(name) any(file.exists(paste0(name,c(".mtx",".bin"))))
mat <- function(name) {
    path <- paste0(name,".bin")
    if (!file.exists(path)) return(as(readMM(paste0(name,".mtx")), "CsparseMatrix"))
    values <- readBin(path,numeric(),n=file.size(path)/8,endian="little")
    matrix(values,nrow=q$widths[[name]])
}
save_dense <- function(x,name) writeBin(as.double(x),paste0(name,".bin"),endian="little")
save_matrix <- function(x, name="x") writeMM(as(Matrix(x,sparse=TRUE),"generalMatrix"), paste0(name,".mtx"))
if (has_matrix("counts")) {
    x <- mat("counts")
    cells <- readtab("cells","character")$id
    features <- readtab("features","character")$id
    dimnames(x) <- list(features,cells)
}
if (file.exists("peaks.csv")) {
    library(GenomicRanges)
    library(Rsamtools)
    peaks <- readtab("peaks", c("character","integer","integer"))
    gr <- GRanges(peaks$chrom,IRanges(peaks$start+1L,peaks$end))
    names(gr) <- paste0(peaks$chrom,":",peaks$start,"-",peaks$end)
    fa <- Rsamtools::FaFile(q$reference)
}
if (!is.null(q$motifs)) {
    library(TFBSTools)
    pfms <- readJASPARMatrix(q$motifs,matrixClass="PFM")
    names(pfms) <- ID(pfms)
}

if (q$package == "edger") {
    library(edgeR)
    meta <- readtab("design",c(condition="character"))
    for (i in unlist(q$categorical)) meta[[i]] <- factor(meta[[i]])
    meta$condition <- factor(meta$condition,levels=c(q$reference,q$case))
    design <- model.matrix(~ .,data=na.fail(meta))
    y <- DGEList(counts=as.matrix(x),group=meta$condition)
    keep <- do.call(filterByExpr,c(list(y,group=meta$condition),q$filter_options))
    y <- normLibSizes(y[keep,,keep.lib.sizes=FALSE],method=q$normalization)
    fit <- do.call(glmQLFit,c(list(y,design=design),modifyList(list(robust=TRUE,legacy=FALSE),kw)))
    test <- glmQLFTest(fit,coef=ncol(design))
    tab <- test$table
    tab$FDR <- p.adjust(tab$PValue,method="BH")
    save_table(tab,"statistics")
    save_table(y$samples,"samples")
    save_table(design,"design",cells)
    save_table(data.frame(keep=keep),"filter",features)
}

if (q$package == "signac") {
    library(Signac)
    arg <- switch(fn, Jaccard=list(x=t(x)), corSparse=list(X=x), list(object=x))
    if (has_matrix("second")) {
        other <- mat("second")
        dimnames(other) <- list(features,readtab("other_cells","character")$id)
        if (fn=="corSparse") kw$Y <- other else kw$y <- t(other)
    }
    result <- do.call(getExportedValue("Signac",fn),c(arg,kw))
    if (fn=="RunSVD") {
        save_table(SeuratObject::Embeddings(result),"embeddings")
        save_table(SeuratObject::Loadings(result),"loadings")
        save_table(data.frame(stdev=SeuratObject::Stdev(result)),"stdev")
    } else if (fn %in% c("RunTFIDF","BinarizeCounts")) {
        save_matrix(result)
    } else if (fn=="FindTopFeatures") {
        save_table(result)
    } else {
        save_table(as.matrix(result),ids=cells)
    }
}

if (q$package == "archr") {
    library(ArchR)
    library(SummarizedExperiment)
    addArchRGenome(q$genome,install=FALSE)
    files <- unlist(q$files,use.names=FALSE)
    if (fn=="createArrowFiles") {
        samples <- unlist(q$samples,use.names=FALSE)
        files <- do.call(ArchR::createArrowFiles,c(list(inputFiles=files,sampleNames=samples,
            outputNames=file.path(q$dest,paste0("sample-",seq_along(files)))),kw))
        save_table(data.frame(sample=samples,arrow=basename(files)),ids=NULL)
    } else {
        folder <- if (fn=="ArchRProject") q$dest else "project"
        p <- do.call(ArchR::ArchRProject,c(list(ArrowFiles=files,outputDirectory=folder,copyArrows=FALSE),
            if (fn=="ArchRProject") kw else list()))
        if (fn=="ArchRProject") {
            saveRDS(p,file.path(folder,"project.rds"))
            save_table(as.data.frame(getCellColData(p)))
        } else if (fn=="getAvailableMatrices") {
            save_table(data.frame(matrix=do.call(getAvailableMatrices,c(list(p),kw))),ids=NULL)
        } else {
            m <- do.call(getMatrixFromProject,c(list(ArchRProj=p,useMatrix=q$matrix_name),kw))
            save_matrix(assay(m))
            ids <- rownames(m)
            if (is.null(ids)) ids <- as.character(seq_len(nrow(m)))
            save_table(as.data.frame(rowData(m)),"var",ids)
            save_table(as.data.frame(colData(m)),"obs",colnames(m))
        }
    }
}

if (q$package=="cicero") {
    library(cicero)
    f <- getExportedValue("cicero",fn)
    if (file.exists("input.csv")) {
        save_table(do.call(f,c(list(readtab("input")),kw)),ids=NULL)
    } else {
        peaks <- sub("^(.+):([0-9]+)-([0-9]+)$","\\1_\\2_\\3",features)
        rownames(x) <- peaks
        pd <- if (file.exists("cells_meta.csv")) readtab("cells_meta") else data.frame(row.names=cells)
        rownames(pd) <- cells
        fd <- data.frame(site_name=peaks,gene_short_name=peaks,row.names=peaks)
        cds <- monocle::newCellDataSet(x,phenoData=new("AnnotatedDataFrame",data=pd),
            featureData=new("AnnotatedDataFrame",data=fd),expressionFamily=VGAM::negbinomial.size(),lowerDetectionLimit=0)
        if ("Size_Factor" %in% names(pd)) Biobase::pData(cds)$Size_Factor <- pd$Size_Factor
        if (fn=="make_cicero_cds") {
            xy <- as.matrix(readtab("coordinates"))
            rownames(xy) <- cells
            result <- do.call(f,c(list(cds=cds,reduced_coordinates=xy),kw))
            if (is.list(result)) {
                save_table(result[[2]],"aggregation",ids=NULL)
                result <- result[[1]]
            }
            save_matrix(Biobase::exprs(result))
            save_table(Biobase::pData(result),"obs")
            save_table(Biobase::fData(result),"var")
        } else {
            genome <- data.frame(chr=names(q$sizes),length=unlist(q$sizes,use.names=FALSE))
            result <- do.call(f,c(list(cds=cds,genomic_coords=genome),kw))
            if (fn=="estimate_distance_parameter") result <- data.frame(distance_parameter=unlist(result))
            save_table(result,ids=NULL)
        }
    }
}

if (q$package=="motifmatchr") {
    library(motifmatchr)
    library(SummarizedExperiment)
    if (is.list(kw$bg)) kw$bg <- unlist(kw$bg)
    mm <- do.call(matchMotifs,c(list(pwms=pfms,subject=gr,genome=fa,out=q$mode),kw))
    if (q$mode=="positions") {
        hits <- as.data.frame(mm)
        save_table(data.frame(motif=hits$group_name,chrom=hits$seqnames,start=hits$start-1L,
            end=hits$end,strand=hits$strand,score=hits$score),ids=NULL)
    } else {
        save_matrix(t(motifMatches(mm)*1))
        save_table(peaks,"obs",names(gr))
        save_table(data.frame(name=name(pfms)),"var",ID(pfms))
        if (q$mode=="scores") {
            save_matrix(t(motifScores(mm)),"layer-scores")
            save_matrix(t(motifCounts(mm)),"layer-counts")
        }
    }
}

if (q$package=="monalisa") {
    library(monaLisa)
    library(SummarizedExperiment)
    seqs <- Biostrings::readDNAStringSet(q$sequences)
    bins <- factor(readtab("bins","character")$bin, levels=unlist(q$levels))
    result <- do.call(calcBinnedMotifEnrR,c(list(seqs=seqs,bins=bins,pwmL=toPWM(pfms)),kw))
    tab <- expand.grid(motif_id=rownames(result),bin=colnames(result))
    for (a in assayNames(result)) tab[[a]] <- as.vector(assay(result,a))
    save_table(tab,ids=NULL)
}

if (q$package=="chromvar") {
    library(chromVAR)
    library(SummarizedExperiment)
    if (fn=="addGCBias") {
        se <- SummarizedExperiment(rowRanges=gr)
        result <- addGCBias(se,genome=fa)
        save_table(data.frame(bias=rowData(result)$bias),ids=names(gr))
    } else if (fn=="computeDeviations") {
        mm <- t(mat("matches"))!=0
        dimnames(mm) <- list(features,readtab("motifs","character")$id)
        bg <- as.matrix(readtab("background"))
        dev <- do.call(computeDeviations,c(list(object=x,annotations=mm,background_peaks=bg),kw))
        save_dense(deviationScores(dev),"x")
        save_dense(deviations(dev),"layer-deviations")
        save_table(as.data.frame(rowData(dev)),"var",colnames(mm))
    } else {
        obj <- x
        if (has_matrix("dev")) {
            d <- as.matrix(mat("dev"))
            dimnames(d) <- dimnames(x)
            obj <- new("chromVARDeviations",SummarizedExperiment(list(deviations=d,z=as.matrix(x))))
        }
        if (file.exists("groups.csv")) kw$groups <- readtab("groups","character")[[1]]
        if (fn=="getBackgroundPeaks") kw$bias <- readtab("bias")$bias
        result <- do.call(getExportedValue("chromVAR",fn),c(list(object=obj),kw))
        if (inherits(result,"dist")) result <- as.matrix(result)
        if (fn=="getBackgroundPeaks") rownames(result) <- features
        if (is.null(dim(result))) {
            ids <- if (fn=="getFragmentsPerSample") cells else if (fn=="getTotalFragments") NULL else features
            result <- data.frame(value=result,row.names=ids)
        }
        save_table(result)
    }
}
