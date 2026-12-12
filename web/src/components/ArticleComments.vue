<script setup lang="ts">
import { t, type MessageKey } from '../siteLocale'
import { computed, defineAsyncComponent, nextTick, onBeforeUnmount, provide, ref, shallowRef, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { FsusAlert, FsusButton, FsusDialog, FsusFormItem, FsusInput } from '@ozwasyd/fsusui'
import { commentAuthorEditDetail, deleteOwnComment, editOwnComment } from '../../contracts/comment-author'
import { comments, type CommentContext, type CommentNode, type CommentRoot } from '../../contracts/comment-read'
import { ApiError } from '../../contracts/client'
import CommentBranch from './CommentBranch.vue'
import type { EditorIntent } from '../article-pilot/comment-editor-contract'
import PublicCommentComposer, { type CommentIdentityMode } from './PublicCommentComposer.vue'
const CommentReportDialog = defineAsyncComponent(() => import('./CommentReportDialog.vue'))
import { currentSession, identityEpoch } from '../session'
import { canOpenCommentEditor, commentAuthorDelete, commentAuthorEdit, commentReply, commentReport, useCommentAuthorEligibility,
  useCommentReportingAvailability } from './commentAuthorActions'

const props = defineProps<{ articleId: number; publication: bigint; island?: boolean; islandWriteEnabled?: boolean }>()
const emit = defineEmits<{ changed: [notice: MessageKey, id?: string] }>()
const route = useRoute()
const roots = shallowRef<CommentRoot[]>([])
const linked = shallowRef<CommentContext | null>()
// Only comment permalinks change the data being read. A heading jump
// should preserve an in-flight request and any pages already expanded.
const target = computed(() => route.hash.match(/^#comment-([1-9][0-9]{0,18})$/)?.[1])
const next = ref<string | null>(null)
const permalinkNodes = computed(() => {
  if (!linked.value) return []
  const window = [...linked.value.siblings, linked.value.target]
  window.sort((left, right) => left.id.length - right.id.length || (left.id > right.id ? 1 : -1))
  return [...linked.value.ancestors, ...window]
})
const loading = ref(false)
const failed = ref(false)
const restart = ref(0)
const commentTitle = ref<HTMLElement>()
const composer = ref<HTMLElement>()
const writeEnabled = ref(false)
const replyAvailable = ref(false)
const replyTarget = shallowRef<{ id: string; name: string }>()
const reportTarget = ref<string>()
const composerOpen = ref(!props.island)
const composerMode = ref<CommentIdentityMode>('public')
const removeTarget = ref<string>()
const removalPending = ref(false)
let removal: AbortController | undefined
const reportingAvailable = useCommentReportingAvailability()
let request: AbortController | undefined
const mutationNotice = ref<MessageKey | ''>('')
const editTarget = shallowRef<{ id: string; session: string }>()
const editDetail = shallowRef<Awaited<ReturnType<typeof commentAuthorEditDetail>>>()
const editBody = ref('')
const editPending = ref(false)
const editProblem = ref<MessageKey | ''>('')
const editContent = computed(() => editBody.value.trim())
const directEdit = computed(() => Boolean(currentSession.value?.canAuthor))
const editReady = computed(() => !!editDetail.value && !editPending.value && !editProblem.value &&
  editContent.value.length > 0 && editContent.value.length <= 1000 && editContent.value !== editDetail.value.body)
let editAction: AbortController | undefined
watch([identityEpoch, () => props.articleId, () => props.publication], () => { mutationNotice.value = '' })
watch([identityEpoch, () => props.publication, () => route.hash], () => { replyTarget.value = undefined }, { flush: 'sync' })
watch([identityEpoch, () => currentSession.value?.siteSessionId, () => props.articleId, () => props.publication,
  () => route.fullPath], () => { closeEditor(); reportTarget.value = undefined }, { flush: 'sync' })
const visibleNodes = computed(() => linked.value ? permalinkNodes.value : roots.value.flatMap(root => [root.node, ...root.preview]))
const authorActions = useCommentAuthorEligibility(() => props.articleId, visibleNodes)

provide(commentReply, {
  available: replyAvailable,
  start(node) {
    if (!replyAvailable.value || node.deleted) return
    replyTarget.value = { id: node.id, name: node.author.displayName }
    void nextTick(() => composer.value?.focus())
  },
})

provide(commentAuthorDelete, id => { void refreshAfterMutation(id, 'comment.deleted') })
provide(commentAuthorEdit, node => { void openEditor(node) })
provide(commentReport, {
  available: reportingAvailable,
  start(node) {
    if (reportingAvailable.value && !node.deleted) reportTarget.value = node.id
  },
})

function onDirectPublished(isReply: boolean) {
  replyTarget.value = undefined
  const notice = isReply ? 'comment.replyPublished' : 'comment.published'
  if (props.island) emit('changed', notice)
  else {
    mutationNotice.value = notice
    restart.value++
  }
}

async function refreshAfterMutation(id: string, message: MessageKey) {
  if (props.island) { emit('changed', message, id); return }
  const epoch = identityEpoch.value
  if (replyTarget.value?.id === id) replyTarget.value = undefined
  mutationNotice.value = message
  restart.value++
  await nextTick()
  if (identityEpoch.value === epoch && (route.hash === `#comment-${id}` || document.activeElement === document.body))
    commentTitle.value?.focus()
}

onBeforeUnmount(() => {
  request?.abort()
  closeEditor()
  removal?.abort()
})

function closeEditor() {
  editAction?.abort()
  editAction = undefined
  editTarget.value = undefined
  editDetail.value = undefined
  editBody.value = ''
  editPending.value = false
  editProblem.value = ''
}

function dismissEditor(done: () => void) {
  closeEditor()
  done()
}

async function openEditor(node: CommentNode) {
  const session = currentSession.value
  if (editTarget.value || !canOpenCommentEditor(node) || !session?.siteSessionId || session.expiresAt <= Date.now()) return
  const controller = new AbortController()
  editAction = controller
  const target = { id: node.id, session: session.siteSessionId }
  editTarget.value = target
  editPending.value = true
  try {
    const detail = await commentAuthorEditDetail(target.id, target.session, controller.signal)
    if (controller.signal.aborted) return
    if (detail.articleId !== props.articleId || detail.publication !== props.publication) {
      editProblem.value = 'comment.articleChanged'
      return
    }
    editDetail.value = detail
    editBody.value = detail.body
  } catch {
    if (!controller.signal.aborted) editProblem.value = 'comment.editOpenFailed'
  } finally {
    if (editAction === controller) {
      editAction = undefined
      editPending.value = false
    }
  }
}

async function saveEdit() {
  const target = editTarget.value
  const detail = editDetail.value
  const session = currentSession.value
  if (!editReady.value || !target || !detail || !session || session.siteSessionId !== target.session || session.expiresAt <= Date.now()) return
  const controller = new AbortController()
  editAction = controller
  editPending.value = true
  try {
    const receipt = await editOwnComment(target.id, detail.currentVersion, editContent.value, target.session, controller.signal)
    if (controller.signal.aborted) return
    closeEditor()
    await refreshAfterMutation(target.id, receipt.moderationStatus === 1 ? 'comment.editSaved' : 'comment.editSubmitted')
  } catch (error) {
    if (!controller.signal.aborted)
      editProblem.value = error instanceof ApiError && error.status === 409
        ? 'comment.editChanged'
        : 'comment.editUnconfirmed'
  } finally {
    if (editAction === controller) {
      editAction = undefined
      editPending.value = false
    }
  }
}

async function load(follow: boolean) {
  if (follow && request) return
  if (!follow) {
    request?.abort()
    roots.value = []
    linked.value = undefined
    writeEnabled.value = false
    next.value = null
  }
  const controller = new AbortController()
  request = controller
  loading.value = true
  failed.value = false
  try {
    if (!follow && target.value) {
      const permalink = await comments.context(props.articleId, target.value, controller.signal)
      if (controller.signal.aborted) return
      writeEnabled.value = permalink.writeEnabled
      linked.value = permalink.context
      if (permalink.context) {
        await nextTick()
        if (!controller.signal.aborted) document.getElementById(`comment-${permalink.context.target.id}`)?.focus()
        return
      }
    }
    const page = await comments.roots(props.articleId, follow ? next.value : null, controller.signal)
    if (!controller.signal.aborted) {
      writeEnabled.value = page.writeEnabled
      const existing = new Set(roots.value.map(root => root.node.id))
      roots.value = [...roots.value, ...page.items.filter(root => !existing.has(root.node.id))]
      next.value = page.cursor
    }
  } catch {
    if (!controller.signal.aborted) failed.value = true
  } finally {
    if (!controller.signal.aborted) {
      loading.value = false
      request = undefined
    }
  }
}

watch([() => props.articleId, () => props.publication, target, restart], () => {
  if (!props.island) void load(false)
}, { immediate: true })

watch(identityEpoch, () => {
  removal?.abort()
  removeTarget.value = undefined
  removalPending.value = false
})

async function deleteFromIsland() {
  const id = removeTarget.value
  const session = currentSession.value
  if (!id || !session?.siteSessionId || session.expiresAt <= Date.now() || removalPending.value) return
  const controller = new AbortController()
  removal = controller
  removalPending.value = true
  try {
    await deleteOwnComment(id, session.siteSessionId, controller.signal)
    if (!controller.signal.aborted) emit('changed', 'comment.deleted', id)
  } catch (error) {
    if (!controller.signal.aborted) emit('changed',
      error instanceof ApiError && error.status === 409 ? 'comment.deleteChanged' : 'comment.deleteUnconfirmed', id)
  } finally {
    if (removal === controller) {
      removal = undefined
      removalPending.value = false
      removeTarget.value = undefined
    }
  }
}

function open(intent: EditorIntent) {
  switch (intent.kind) {
    case 'write':
      replyTarget.value = undefined
      composerMode.value = intent.mode ?? 'public'
      composerOpen.value = true
      break
    case 'reply':
      replyTarget.value = { id: intent.node.id, name: intent.node.author.displayName }
      composerOpen.value = true
      break
    case 'edit':
      void openEditor(intent.node)
      break
    case 'delete':
      removeTarget.value = intent.node.id
      break
    case 'report':
      reportTarget.value = intent.node.id
      break
  }
}

function clearReply() { replyTarget.value = undefined }

defineExpose({ open, clearReply })
</script>

<template>
  <section :class="island ? undefined : 'article-comments'" aria-labelledby="article-comments-title">
    <template v-if="!island">
    <h2 id="article-comments-title" ref="commentTitle" class="article-comments-heading" tabindex="-1">{{ t('comment.heading') }}</h2>
    <p v-if="mutationNotice" class="comment-status" role="status">{{ t(mutationNotice) }}</p>
    <p v-if="linked === null" class="comment-status" role="status">{{ t('comment.unavailable') }}</p>
    <p v-if="loading" class="comment-status" role="status">{{ t('comment.loading') }}</p>
    <template v-if="linked">
      <ol class="comment-roots" role="list">
        <CommentBranch v-for="node in permalinkNodes"
          :key="node.id" :article-id="articleId" :node="node" :target="target" :can-delete="authorActions.deletable.has(node.id)"
          :can-edit="authorActions.editable.has(node.id)"
          :thread-open="node.depth === 0 || linked.ancestors.some(root => root.id === node.rootId && !root.deleted)" context-only />
      </ol>
      <p class="comment-list-footer">
        <RouterLink class="comment-all-link" :to="{ hash: '#article-comments-title' }">{{ t('comment.all') }}</RouterLink>
      </p>
    </template>
    <ol v-else-if="roots.length" class="comment-roots" role="list">
      <CommentBranch v-for="root in roots" :key="root.node.id" :article-id="articleId" :node="root.node" :preview="root.preview"
        :can-delete="authorActions.deletable.has(root.node.id)" :preview-deletions="authorActions.deletable"
        :can-edit="authorActions.editable.has(root.node.id)" :preview-edits="authorActions.editable" :thread-open="!root.node.deleted" />
    </ol>
    <p v-else-if="!loading && !failed" class="comment-empty muted">{{ t('comment.empty') }}</p>
    <FsusAlert v-if="failed" class="comment-alert" tone="danger" :title="t('comment.loadFailed')" :closable="false" :show-icon="false" />
    <div v-if="failed || (next && !loading)" class="comment-list-footer">
      <FsusButton v-if="failed" variant="ghost" @click="roots.length && next ? load(true) : restart++">{{ t('comment.retry') }}</FsusButton>
      <FsusButton v-else-if="next && !loading" variant="ghost" @click="load(true)">{{ t('comment.more') }}</FsusButton>
    </div>
    </template>
    <FsusDialog :open="!!editTarget" :title="t('comment.editTitle')" destroy-on-close
      :close-on-click-backdrop="false" :before-close="dismissEditor" width="min(calc(100vw - 2rem), 36rem)">
      <p v-if="editPending" role="status">{{ editDetail ? t('comment.editSaving') : t('comment.loadingOne') }}</p>
      <template v-if="editDetail">
        <p>{{ t(directEdit ? 'comment.editDirectNotice' : 'comment.editReviewNotice') }}</p>
        <FsusFormItem :label="t('comment.editedInput')">
          <FsusInput :model-value="editBody" @update:model-value="value => editBody = String(value)" type="textarea" v-bind="{ rows: 5, maxlength: 1000 }"
            :disabled="editPending" :readonly="!!editProblem" />
        </FsusFormItem>
      </template>
      <FsusAlert v-if="editProblem" :title="t(editProblem)" tone="danger" :closable="false" :show-icon="false" />
      <template #footer>
        <FsusButton native-type="button" @click="closeEditor">{{ editProblem ? t('comment.close') : t('comment.cancel') }}</FsusButton>
        <FsusButton v-if="editDetail && !editProblem" native-type="button" variant="primary" :disabled="!editReady"
          :loading="editPending" @click="saveEdit">{{ t(directEdit ? 'comment.saveDirect' : 'comment.saveReview') }}</FsusButton>
      </template>
    </FsusDialog>
    <FsusDialog v-if="island && removeTarget" :open="true" :title="t('comment.deleteTitle')"
      :close-on-click-backdrop="false" width="min(calc(100vw - 2rem), 28rem)" @update:open="value => { if (!value && !removalPending) removeTarget = undefined }">
      <p>{{ t('comment.deleteNotice') }}</p>
      <template #footer>
        <FsusButton native-type="button" :disabled="removalPending" @click="removeTarget = undefined">{{ t('comment.keep') }}</FsusButton>
        <FsusButton native-type="button" variant="danger" :loading="removalPending" @click="deleteFromIsland">{{ t('comment.delete') }}</FsusButton>
      </template>
    </FsusDialog>
    <CommentReportDialog v-if="reportTarget" :article-id="articleId" :comment-id="reportTarget" @close="reportTarget = undefined" />
    <div v-if="publication" ref="composer" class="comment-composer-slot" tabindex="-1">
      <PublicCommentComposer v-if="composerOpen" :article-id="articleId" :publication="publication"
        :write-enabled="island ? islandWriteEnabled : writeEnabled" :reply="replyTarget" :initial-mode="composerMode"
        @availability="value => replyAvailable = value" @cancel="replyTarget = undefined" @published="onDirectPublished" />
    </div>
  </section>
</template>

<style scoped src="./article-comments.css"></style>
