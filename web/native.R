# Data-only public R exports. No parse/eval, user code, or arbitrary namespace.
suppressPackageStartupMessages(library(jsonlite))
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
# Read installed argument documentation as text, without evaluating examples.
argument_help <- function(package) {
  docs <- list()
  tag <- function(x, key) identical(attr(x, 'Rd_tag'), key)
  plain <- function(x) {
    if (tag(x, 'USERMACRO')) return('')
    if (tag(x, 'COMMENT') || tag(x, '\\Sexpr')) return('')
    if (!is.list(x)) return(paste(as.character(x), collapse=''))
    if (tag(x, '\\ifelse')) return(plain(x[[3]]))
    paste(vapply(x, plain, ''), collapse='')
  }
  text <- function(x) trimws(gsub('[[:space:]]+', ' ', plain(x)))
  for (page in tools::Rd_db(package)) {
    aliases <- vapply(Filter(function(x) tag(x, '\\alias'), page), text, '')
    fields <- list()
    for (section in Filter(function(x) tag(x, '\\arguments'), page)) {
      for (item in section) if (tag(item, '\\item') && length(item)==2L) {
        for (key in trimws(strsplit(text(item[[1]]), ',', fixed=TRUE)[[1]]))
          fields[[key]] <- text(item[[2]])
      }
    }
    for (name in aliases) docs[[name]] <- fields
  }
  docs
}
metadata <- function(package, name) {
  fn <- getExportedValue(package, name)
  effective <- fn
  method <- tryCatch(getS3method(name, 'default', optional=TRUE, envir=asNamespace(package)), error=function(e) NULL)
  method_label <- 'default method'
  if(is.null(method) && methods::isGeneric(name,where=asNamespace(package))) {
    # matchMotifs converts the adapter's PFMatrixList to PWMatrixList and
    # forwards ... to the GenomicRanges method.
    signature <- if(package=='motifmatchr' && name=='matchMotifs') c('PWMatrixList','GenomicRanges') else 'Matrix'
    method <- tryCatch(methods::selectMethod(fn,signature=signature,optional=TRUE),error=function(e) NULL)
    method_label <- paste(paste(signature,collapse=', '),'method')
  }
  if (!is.null(method)) effective <- method
  formal <- formals(effective)
  # Installed S4 methods often expose (object, ...) and delegate to a literal
  # .local function. Inspect its formal pairlist without evaluating its body or
  # expression defaults. The selected export still performs native dispatch.
  expressions <- as.list(body(effective))
  for(expression in expressions) {
    if(is.call(expression) && identical(expression[[1]],as.name('<-')) &&
       identical(expression[[2]],as.name('.local'))) {
      if(is.function(expression[[3]])) formal <- formals(expression[[3]])
      else if(is.call(expression[[3]]) && identical(expression[[3]][[1]],as.name('function'))) formal <- expression[[3]][[2]]
    }
  }
  parameters <- lapply(names(formal), function(key) {
    missing <- identical(formal[key],setNames(alist(a=),key))
    if(missing) return(list(name=key,kind='value',annotation='',required=key!='...',
      parameter_kind=if(key=='...') 'VAR_KEYWORD' else 'POSITIONAL_OR_KEYWORD',
      default_known=FALSE,default=NULL,default_label=if(key=='...') 'Variadic' else 'Required'))
    value <- formal[[key]]
    known <- is.null(value) || (is.atomic(value) && !anyNA(value) && (!is.numeric(value) || all(is.finite(value))))
    kind <- if(missing) 'value' else if (is.logical(value)) 'boolean' else if (is.integer(value)) 'integer' else if (is.double(value)) 'number' else if (is.character(value)) 'string' else 'value'
    list(name=key, kind=kind, annotation='', required=missing && key != '...',
      parameter_kind=if (key == '...') 'VAR_KEYWORD' else 'POSITIONAL_OR_KEYWORD',
      default_known=known, default=if(known) value else NULL,
      default_label=paste(deparse(value),collapse=' '), native_default=if(!known) paste(deparse(value),collapse=' ') else NULL)
  })
  for (i in seq_along(parameters))
    parameters[[i]]$help <- docs[[name]][[parameters[[i]]$name]]
  list(name=name, signature=paste(deparse(args(effective)),collapse=' '), parameters=parameters,
    description=if(is.null(method)) '' else paste('Installed generic; defaults shown for its',method_label), limitation=NULL)
}
if (args[[1]] == '--discover') {
  package <- args[[2]]
  exports <- getNamespaceExports(package)
  docs <- argument_help(package)
  names <- sort(exports[vapply(exports, function(n) is.function(getExportedValue(package,n)), logical(1))])
  selected <- if(length(args) > 2 && nzchar(args[[3]])) args[[3]] else NULL
  values <- if(is.null(selected)) lapply(names,function(n)list(name=n)) else lapply(if(selected=='*') names else intersect(names,selected), function(n)
    tryCatch(metadata(package,n),error=function(e)list(name=n,parameters=list(),limitation='Installed signature unavailable')))
  encoded <- toJSON(list(package=package,version=as.character(packageVersion(package)),functions=values),auto_unbox=TRUE,null='null',digits=NA)
  if(length(args)>3) writeLines(encoded,args[[4]]) else cat(encoded)
  quit(status=0)
}
request <- fromJSON(args[[1]], simplifyVector=FALSE)
root <- request$stage
write_json <- function(value, name) jsonlite::write_json(value,file.path(root,name),auto_unbox=TRUE,null='null',digits=NA)
executed <- FALSE
# RDS can serialize live resources whose restored state is unusable (notably
# external pointers). Refuse those by structure, not by scientific class name.
check_resources <- function(value) {
  kind <- typeof(value)
  if(kind %in% c('externalptr','weakref','environment','closure','builtin','special') || inherits(value,'connection'))
    stop(paste('Cannot save runtime resource',kind,'in',paste(class(value),collapse='/')))
  if(is.list(value) || is.pairlist(value) || is.expression(value) || is.call(value)) {
    for(member in as.list(value)) check_resources(member)
  }
  # Attributes include S4 slots and formula environments.
  for(attribute in attributes(value)) check_resources(attribute)
}
tryCatch({
  package <- request$package; name <- request[['function']]
  fn <- getExportedValue(package,name)
  # Only homogeneous, nonempty scalar sequences default to vectors.
  ordinary <- function(x) {
    if(is.list(x) && is.null(names(x)) && length(x) &&
       all(vapply(x,function(item) is.atomic(item) && length(item)==1L,logical(1))) &&
       length(unique(vapply(x,typeof,character(1))))==1L) return(unlist(x,recursive=FALSE))
    x
  }
  inputs <- lapply(request$inputs,function(binding) {
    if(binding$adapter == 'rds') return(readRDS(binding$path))
    if(binding$adapter == 'r_matrix') {
      value <- readMM(binding$path)
      if(isTRUE(binding$dense)) value <- as.matrix(value)
      if(!is.null(binding$row_names)) rownames(value) <- unlist(binding$row_names)
      if(!is.null(binding$column_names)) colnames(value) <- unlist(binding$column_names)
      return(value)
    }
    if(binding$adapter == 'r_dataframe') return(read.table(binding$path,sep=binding$separator,header=TRUE,check.names=FALSE,stringsAsFactors=FALSE))
    if(binding$adapter %in% c('value','list','vector')) {
      x <- if(!is.null(binding$json)) parse_json(binding$json,simplifyVector=FALSE) else binding$value
      if(binding$adapter == 'list') return(x)
      if(binding$adapter == 'vector') return(unlist(x,recursive=FALSE))
      return(ordinary(x))
    }
    stop(paste('Unsupported R input adapter:',binding$adapter))
  })
  parameters <- lapply(request$parameters,ordinary)
  supplied <- c(inputs,parameters)
  arguments <- c(supplied[setdiff(names(supplied),'...')],supplied[['...']])
  setwd(file.path(root,'work'))
  before_devices <- grDevices::dev.list()
  value <- do.call(fn,arguments)
  executed <- TRUE
  receipt <- list(native_execution='succeeded',package=package,version=as.character(packageVersion(package)),function_name=name,
    supplied_parameters=request$parameters,native_output_type=paste(class(value),collapse='/'))
  write_json(receipt,'execution.json')
  # Finish only devices opened by this call, so actual native graphics files
  # are flushed before the ordinary produced-file snapshot. Never plot again.
  for(device in setdiff(grDevices::dev.list(),before_devices)) grDevices::dev.off(device)
  preview <- function(value, returned) {
    clip <- function(x) if(is.character(x)) substr(x,1,500) else x
    if(typeof(value) %in% c('logical','integer','double','character') && !is.object(value) && is.null(dim(value))) returned$preview <- as.list(clip(head(value,12)))
    if(is.matrix(value) && typeof(value) %in% c('logical','integer','double','character') && !is.object(value)) returned$preview <- clip(value[seq_len(min(nrow(value),8)),seq_len(min(ncol(value),8)),drop=FALSE])
    if(is.data.frame(value)) {
      small <- value[seq_len(min(nrow(value),8)),seq_len(min(ncol(value),8)),drop=FALSE]
      if(all(vapply(small,function(x) typeof(x) %in% c('logical','integer','double','character') && !is.object(x),logical(1)))) returned$preview <- lapply(small,clip)
    }
    returned
  }
  retain <- function(value, name) {
    if(is.null(value)) return(list(type='R.NULL',encoding='json',value=NULL))
    check_resources(value)
    file <- paste0(name,'.rds');saveRDS(value,file.path(root,'objects',file),version=3)
    dimensions <- dim(value)
    descriptor <- list(type=paste0('R.',paste(class(value),collapse='/')),encoding='r',file=file,
      classes=as.list(class(value)),r_type=typeof(value),
      shape=if(is.null(dimensions)) list(length(value)) else as.list(dimensions),
      names=as.list(substr(head(names(value),12),1,500)),
      slots=if(isS4(value)) as.list(head(methods::slotNames(value),12)) else list())
    tryCatch(preview(value, descriptor), error=function(e) descriptor)
  }
  export_errors <- structure(list(), names=character())
  export <- function(x, label) tryCatch(retain(x,label), error=function(e) {
    unlink(file.path(root,'objects',paste0(label,'.rds')))
    export_errors[[label]] <<- conditionMessage(e)
    list(type=paste0('R.',paste(class(x),collapse='/')),encoding='summary')
  })
  returned <- export(value,'return')
  saved <- structure(list(), names=character())
  for(key in request$save_inputs) saved[[key]] <- export(supplied[[key]],paste0('input-',length(saved)))
  result <- list(return_value=returned,modified_inputs=saved,produced_files=list())
  if(length(export_errors)) result$export_errors <- export_errors
  write_json(result,'result.json')
  write_json(result,'preview.json')
  receipt$result_representation <- if(length(export_errors)) 'partial' else 'succeeded';write_json(receipt,'execution.json')
}, error=function(e) {
  write_json(list(message=conditionMessage(e),type=class(e)[[1]],native_execution=if(executed)'succeeded' else 'failed',result_representation=if(executed)'failed' else 'not_started'),'error.json')
  quit(status=1)
})
